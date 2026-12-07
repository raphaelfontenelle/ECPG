"""Ollama provider for LLM4AD/MLES that honors the HttpsApi message contract.

Why this exists
---------------
The stock ``LocalOllamaLLM`` forwards only ``prompt`` and ignores ``messages``.
MLES operators ``m1``, ``m2``, ``m1_M`` and ``m2_M`` call
``draw_sample(prompt="", messages=[...])``, so with the stock provider they
sent an empty prompt and silently failed to register. This class mirrors the
message handling of ``HttpsApi`` and speaks to Ollama's ``/api/chat``.

Image safety
------------
Ollama silently drops images sent to a text-only model, so a blind model would
appear to run multimodal operators. At start-up the provider reads each
model's ``capabilities`` from ``/api/show`` and, for every call that carries
images, either routes it to ``vision_model`` (decoupled perception), sends it
to the main model if that model has ``vision``, or refuses with an error.
Images are never dropped silently.

Logging
-------
Every call goes to ``log_path`` (JSON Lines): serving model, message and image
counts, latency, tokens, outcome, the head of the prompt and the response text,
so parse failures can be diagnosed later. With a ``labeler`` (prompt text -> name) each
entry also carries ``operator``, the label of the prompt that made the call. The response is stored whole unless
``response_chars`` sets a cap; ``response_len`` is always its true length, so a
capped entry can be told apart (the parse doctor cannot replay a cut answer).

Sampling parameters are not overridden: models run with their Modelfile
defaults, as the ECPG generator did in the thesis. Only ``num_ctx`` is set.

Reasoning ("thinking") models
-----------------------------
``think=None`` leaves the model's default; ``True``/``False`` is sent to Ollama
as the ``think`` request field. Reasoning text arrives in ``message.thinking``
and never reaches the caller, but it is generated inside the same context
window and counted in ``eval_tokens``; ``thinking_chars`` in the log shows its
size per call.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, List, Optional

from ...base import LLM


class OllamaChatLLM(LLM):
    def __init__(
        self,
        model_name: str,
        base_url: str = "http://localhost:11434",
        num_ctx: int = 16384,
        timeout: int = 600,
        max_retries: int = 5,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        num_predict: Optional[int] = None,
        think: Optional[bool] = None,
        vision_model: Optional[str] = None,
        vision_url: Optional[str] = None,
        log_path: Optional[str] = None,
        response_chars: Optional[int] = None,
        labeler=None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.options = {"num_ctx": int(num_ctx)}
        if temperature is not None:
            self.options["temperature"] = float(temperature)
        if top_p is not None:
            self.options["top_p"] = float(top_p)
        if num_predict is not None:
            self.options["num_predict"] = int(num_predict)
        self.think = think
        self.response_chars = None if response_chars is None else int(response_chars)
        self.labeler = labeler  # optional: prompt text -> label stored as ``operator`` in the log
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_lock = threading.Lock()
        self.last_call: dict = {}  # eval_tokens / thinking_chars / latency of the most recent successful call
        self.calls = 0
        self.failures = 0
        self.refusals = 0

        self.capabilities = self._capabilities(self.model_name, self.base_url)
        self.vision_model = vision_model
        self.vision_url = (vision_url or base_url).rstrip("/")
        self.vision_capabilities = None
        if vision_model:
            self.vision_capabilities = self._capabilities(vision_model, self.vision_url)
            if self.vision_capabilities is not None and "vision" not in self.vision_capabilities:
                raise ValueError(f"vision_model {vision_model!r} reports no vision capability: {self.vision_capabilities}")

    # ------------------------------------------------------------------ #
    @staticmethod
    def _capabilities(model: str, url: str) -> Optional[list]:
        try:
            request = urllib.request.Request(f"{url}/api/show", data=json.dumps({"model": model}).encode("utf-8"),
                                             headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read().decode("utf-8")).get("capabilities")
        except Exception:
            return None  # unknown (server down or old Ollama)

    def _route(self, n_images: int):
        """Return (model, url) for a call, or raise if images would be dropped."""
        if not n_images:
            return self.model_name, self.base_url
        if self.vision_model:
            return self.vision_model, self.vision_url
        if self.capabilities is not None and "vision" not in self.capabilities:
            raise PermissionError(f"{self.model_name} has no vision capability; refusing to send {n_images} "
                                  f"image(s) that Ollama would drop silently")
        return self.model_name, self.base_url

    # ------------------------------------------------------------------ #
    @staticmethod
    def _openai_messages(prompt: str | Any, messages_input, image64s) -> List[dict]:
        if messages_input is not None:
            return [messages_input] if isinstance(messages_input, dict) else list(messages_input)
        if not isinstance(prompt, str):
            return list(prompt)
        text = prompt.strip()
        if image64s:
            content = [{"type": "text", "text": text}]
            for image in image64s:
                content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}})
            return [{"role": "user", "content": content}]
        return [{"role": "user", "content": text}]

    @staticmethod
    def _to_ollama(messages: List[dict]) -> List[dict]:
        converted = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            if isinstance(content, str):
                converted.append({"role": role, "content": content})
                continue
            texts, images = [], []
            for part in content:
                kind = part.get("type")
                if kind == "text":
                    texts.append(part.get("text", ""))
                elif kind == "image_url":
                    url = part.get("image_url", {}).get("url", "")
                    images.append(url.split("base64,", 1)[1] if "base64," in url else url)
            entry = {"role": role, "content": "\n".join(t for t in texts if t)}
            if images:
                entry["images"] = images
            converted.append(entry)
        return converted

    # ------------------------------------------------------------------ #
    def draw_sample(self, prompt: str | Any, *args, **kwargs) -> str:
        messages = self._to_ollama(self._openai_messages(prompt, kwargs.get("messages"), kwargs.get("image64s")))
        n_images = sum(len(m.get("images", [])) for m in messages)
        n_chars = sum(len(m.get("content", "")) for m in messages)
        prompt_head = (messages[-1].get("content", "") if messages else "")[:300]
        operator = None
        if self.labeler is not None:
            try:
                operator = self.labeler("\n".join(m.get("content", "") for m in messages))
            except Exception:
                operator = "unknown"
        try:
            model, url = self._route(n_images)
        except PermissionError as exc:
            self._log(None, n_images, n_chars, 0.0, 0, f"refused: {exc}", None, prompt_head, None, refused=True,
                      operator=operator)
            raise RuntimeError(str(exc)) from exc

        payload = {"model": model, "messages": messages, "stream": False, "options": self.options, "keep_alive": -1}
        # Send the switch only to a model that can reason (or whose capabilities are unknown).
        serving_caps = self.vision_capabilities if (self.vision_model and model == self.vision_model) else self.capabilities
        if self.think is not None and (serving_caps is None or "thinking" in serving_caps):
            payload["think"] = self.think
        body = json.dumps(payload).encode("utf-8")

        started = time.time()
        last_error: Optional[str] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                request = urllib.request.Request(f"{url}/api/chat", data=body,
                                                 headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                text = data["message"]["content"]
                self.last_call = {"eval_tokens": data.get("eval_count"), "latency_s": round(time.time() - started, 2),
                                  "thinking_chars": len(data["message"].get("thinking") or "")}
                self._log(model, n_images, n_chars, time.time() - started, attempt, None, data, prompt_head, text,
                          operator=operator)
                return text
            except urllib.error.HTTPError as exc:
                last_error = f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}"
                if 400 <= exc.code < 500:
                    break
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"[:300]
            time.sleep(min(2 ** attempt, 30))

        self._log(model, n_images, n_chars, time.time() - started, self.max_retries, last_error, None, prompt_head, None,
                  operator=operator)
        raise RuntimeError(f"OllamaChatLLM: request failed after {self.max_retries} attempts: {last_error}")

    def _log(self, model, n_images, n_chars, latency, attempts, error, data, prompt_head, response, refused=False,
             operator=None) -> None:
        with self._log_lock:
            self.calls += 1
            if error:
                self.failures += 1
            if refused:
                self.refusals += 1
            if not self.log_path:
                return
            record = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "served_by": model,
                "n_messages": None if data is None and model is None else (data or {}).get("_n", None),
                "n_images": n_images,
                "prompt_chars": n_chars,
                "latency_s": round(latency, 2),
                "attempts": attempts,
                "ok": error is None,
                "refused": refused,
                "error": error,
                "eval_tokens": (data or {}).get("eval_count"),
                "thinking_chars": len(((data or {}).get("message") or {}).get("thinking") or ""),
                "prompt_tokens": (data or {}).get("prompt_eval_count"),
                "prompt_head": prompt_head,
                "operator": operator,
                "response_len": None if response is None else len(response),
                "response": None if response is None else response[: self.response_chars],
            }
            record.pop("n_messages")
            with self.log_path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")

    def close(self) -> None:
        pass
