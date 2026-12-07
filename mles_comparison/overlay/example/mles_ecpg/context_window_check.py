#!/usr/bin/env python3
"""Context-window check of the ECPG and MLES campaigns.

Why: the ECPG code calls ran with a context window of 8,192 tokens and the MLES runs with 16,384. A
reviewer asks whether any ECPG prompt was cut at 8,192. The thesis also says that the vision calls of
ECPG ran on the default of the model server, while the public code sets 8,192 on every call. This
script collects what settles both points.

What it does (it only reads the campaign files; it writes one JSON file and prints a report):
  1. THE CODE THAT RAN     the lines of the ECPG code and launch scripts that set the context window,
                           build the requests to the model server and extract the video frames; and
                           what the job logs of the ECPG runs say about the path the vision calls took;
  2. SERVER LOGS           the model-server logs still on disk: lines that report a cut prompt and the
                           context sizes the server was started with;
  3. MLES CALL LOGS        the prompt and answer tokens that the server reported for every call of
                           the completed MLES runs, against 16,384;
  4. ECPG PROMPT FILES     the size in bytes of every prompt and answer file of the published ECPG
                           runs (the 30 folders per configuration of the selection replay);
  5. ECPG CODE CALLS       the largest of those prompts and answers, counted in tokens by the model
                           server itself (qwen3-coder:30b), against 8,192;
  6. VISION CALLS          one real vision request per environment (qwen3-vl:8b, ten frames of a stored
                           video and the stored prompt text), sent without a context option, with
                           8,192 and with 16,384: tokens counted and the context the server gave.
Parts 5 and 6 need the model server (--ollama-url); without it they are skipped.

A prompt is counted by sending it with num_predict = 1 (one token of answer) and reading
prompt_eval_count. A short unique line is put in front of every counted text so that the server cannot
reuse a cached prefix; the counts are therefore a few tokens above the true ones.

Python standard library; OpenCV (cv2) is used to read the video frames when it is installed.

  python example/mles_ecpg/context_window_check.py --ollama-url http://127.0.0.1:11434
"""

from __future__ import annotations

import argparse
import base64
import heapq
import json
import os
import platform
import re
import statistics
import struct
import subprocess
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPT_NAME = re.compile(r"^\d{8}_\d{6}_(?:\d+_)?(?:gen\d+_pop\d+_(?:iter\d+_)?)?(?P<type>.+)_prompt\.txt$")
CODE_TYPES = ("initial_policy", "variation", "aggressive_variation", "improve_policy", "fix_errors")
VISION_TYPE = "analyze_video"
ECPG_CTX, MLES_CTX, COUNT_CTX = 8192, 16384, 16384
CODE_MODEL, VISION_MODEL = "qwen3-coder:30b", "qwen3-vl:8b"
RULE = "=" * 80
CODE_LINES = re.compile(r"num_ctx|context_length|CONTEXT_LENGTH|[\"']options[\"']|/api/generate|/api/chat|NUM_FRAMES_PER_VIDEO"
                        r"|scale=|def analyze_video|def _extract_frames|def _extract_keyframes|def _call_ollama"
                        r"|VIDEO_ANALYSIS_LLM|CODE_GENERATION_LLM|ollama\.(chat|generate)\(")
STRONG_LINES = re.compile(r"num_ctx|CONTEXT_LENGTH|/api/generate|/api/chat|ollama\.(chat|generate)\(")
SETTING_LINES = re.compile(r"^\s*(NUM_FRAMES_PER_VIDEO|VIDEO_ANALYSIS_LLM_\w+|CODE_GENERATION_LLM_\w+)\s*=")
FRAME_FILES = re.compile(r"video|frame|llm|wrapper|ollama|vl_manager", re.I)
FRAME_LINES = re.compile(r"linspace\(|duration \* 0\.\d|start_time\s*=|end_time\s*=|select=not\(mod|num_frames\s*=\s*\S"
                         r"|def extract_video_frames|def _extract|def analyze_video|extract_video_frames\("
                         r"|_extract_keyframes_from_video\(|_extract_frames_as_base64\(")
SCRIPT_LINES = re.compile(r"ollama serve|OLLAMA_[A-Z_]+=")
# What the ECPG code prints when it starts and when it sends a video to the vision model (literal text).
MARKERS = {
    "[HYBRID LLM] Video Analysis:": re.compile(r"\[HYBRID LLM\] Video Analysis:\s*(.{1,60})"),
    "[HYBRID LLM] Code Generation:": re.compile(r"\[HYBRID LLM\] Code Generation:\s*(.{1,60})"),
    "[LLM MANAGER] Initializing Ollama with model:": re.compile(r"\[LLM MANAGER\] Initializing Ollama with model:\s*(\S+)"),
    "[OllamaLLM] Analyzing": re.compile(r"\[OllamaLLM\] Analyzing (\d+ (?:frames from \d+ video\(s\)|images))"),
    "[OllamaLLM] Extracted": re.compile(r"\[OllamaLLM\] Extracted (\d+ frames)"),
    "[FRAME EXTRACTOR]": re.compile(r"\[FRAME EXTRACTOR\] (Extracting \d+ frames)"),
    "[LOCAL LLM] Using": re.compile(r"\[LOCAL LLM\] Using (\S+)"),
    "[DUAL-VIDEO]": re.compile(r"(\[DUAL-VIDEO\])"),
}
CAMPAIGN_PERIOD = (time.mktime((2025, 12, 1, 0, 0, 0, 0, 0, -1)), time.mktime((2026, 5, 15, 0, 0, 0, 0, 0, -1)))
LOG_CUT = re.compile(r"truncat", re.I)
LOG_CTX = re.compile(r"(?:--ctx-size|n_ctx(?:_per_seq)?\s*=|num_ctx[=:]|NumCtx:|context(?:_length)?=)\s*\"?(\d{3,7})")
STAND_IN_SIZES = {"LunarLander-v3": (600, 400), "Pendulum-v1": (500, 500)}
SHORT = {"LunarLander-v3": "lunar", "Reacher-v5": "reacher", "Swimmer-v5": "swimmer", "Pendulum-v1": "pendulum",
         "HalfCheetah-v5": "cheetah"}


def say(text: str = "") -> None:
    print(text, flush=True)


def body_of(path: str) -> tuple:
    """Text of a saved prompt or answer without the header the ECPG code puts in front of it."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = text.split("\n")
    rules = [i for i, line in enumerate(lines[:12]) if line.strip() == RULE]
    if len(rules) >= 2:
        rest = lines[rules[1] + 1:]
        if rest and not rest[0].strip():
            rest = rest[1:]
        return "\n".join(rest), True
    return text, False


# --------------------------------------------------------------------------- 1. the code that ran
def code_that_ran(eureka: Path) -> dict:
    found = {"folder": str(eureka), "python": [], "scripts": [], "problem": None}
    if not eureka.is_dir():
        found["problem"] = "folder not found"
        return found
    folders = [eureka] + [eureka / name for name in ("src", "scripts") if (eureka / name).is_dir()]
    for folder in folders:
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix not in (".py", ".sh", ".bak") and ".py." not in path.name:
                continue
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
            except OSError:
                continue
            if path.suffix == ".sh":
                pattern = SCRIPT_LINES
            elif any(STRONG_LINES.search(line) for line in lines):
                pattern = CODE_LINES          # a file that talks to the model server: every relevant line
            else:
                pattern = SETTING_LINES       # any other file: only the settings of frames and models
            frames = path.suffix != ".sh" and bool(FRAME_FILES.search(path.name))   # and how the frames are chosen
            hits = [(n + 1, line.strip()[:170]) for n, line in enumerate(lines)
                    if pattern.search(line) or (frames and FRAME_LINES.search(line))]
            if hits:
                entry = {"file": str(path.relative_to(eureka)), "modified": time.strftime("%Y-%m-%d", time.localtime(path.stat().st_mtime)),
                         "mtime": path.stat().st_mtime, "lines": hits[:60], "more": max(0, len(hits) - 60)}
                found["scripts" if path.suffix == ".sh" else "python"].append(entry)
    found["scripts"].sort(key=lambda e: -e["mtime"])
    return found


def job_log_markers(folders: list, run_folders: list, per_file: int = 3_000_000, max_files: int = 400) -> dict:
    """Counts, in the text logs of the ECPG jobs, the lines the code prints about the vision path.

    Two groups, so that a log copied or touched later is not lost: files last modified inside the period
    of the campaign (and the logs kept inside the run folders), and files with any other date.
    """
    suffixes = (".log", ".out", ".err", ".txt")
    groups = {"campaign_period": [], "other_dates": []}
    for folder in folders:
        if not folder.is_dir():
            continue
        for path in folder.iterdir():
            try:
                if path.is_file() and path.suffix in suffixes and "ollama" not in path.name.lower():
                    inside = CAMPAIGN_PERIOD[0] <= path.stat().st_mtime <= CAMPAIGN_PERIOD[1]
                    groups["campaign_period" if inside else "other_dates"].append(path)
            except OSError:
                continue
    for folder in run_folders:
        for sub in (folder, folder / "logs"):
            if sub.is_dir():
                groups["campaign_period"] += [q for q in sub.iterdir() if q.is_file() and q.suffix in suffixes]
    result = {}
    for name, files in groups.items():
        files = sorted(set(files), key=lambda q: q.stat().st_mtime)
        out = {"files_found": len(files), "files_read": 0, "files_with_a_marker": 0,
               "markers": {key: {} for key in MARKERS}, "first_file": {}}
        for path in files[:max_files]:
            try:
                with path.open("rb") as handle:
                    text = handle.read(per_file).decode("utf-8", "replace")
            except OSError:
                continue
            out["files_read"] += 1
            seen = False
            for key, pattern in MARKERS.items():
                for value in pattern.findall(text):
                    value = value.strip()
                    out["markers"][key][value] = out["markers"][key].get(value, 0) + 1
                    out["first_file"].setdefault(key, str(path))
                    seen = True
            out["files_with_a_marker"] += seen
        result[name] = out
    return result


# --------------------------------------------------------------------------- 2. server logs
def scan_server_log(path: Path, limit_bytes: int = 600_000_000) -> dict:
    out = {"file": str(path), "bytes": path.stat().st_size, "modified": time.strftime("%Y-%m-%d", time.localtime(path.stat().st_mtime)),
           "cut_lines": 0, "cut_examples": [], "context_sizes": {}, "read_whole": True}
    read = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                read += len(line)
                if read > limit_bytes:
                    out["read_whole"] = False
                    break
                if LOG_CUT.search(line):
                    out["cut_lines"] += 1
                    if len(out["cut_examples"]) < 3:
                        out["cut_examples"].append(line.strip()[:260])
                for size in LOG_CTX.findall(line):
                    out["context_sizes"][size] = out["context_sizes"].get(size, 0) + 1
    except OSError as error:
        out["problem"] = str(error)
    return out


def server_logs(folders: list, extra: list) -> list:
    paths = []
    for folder in folders:
        if folder.is_dir():
            paths += [p for p in folder.iterdir() if p.is_file() and "ollama" in p.name.lower() and p.suffix in (".log", ".out", ".err")]
    paths += [p for p in extra if p.is_file()]
    return [scan_server_log(p) for p in sorted(set(paths))]


# --------------------------------------------------------------------------- 3. MLES call logs
def mles_calls(campaign: Path) -> list:
    groups = []
    if not campaign.is_dir():
        return groups
    for cond in sorted(p for p in campaign.iterdir() if p.is_dir() and p.name in ("A", "B")):
        for env in sorted(p for p in cond.iterdir() if p.is_dir()):
            runs, prompts, sums, at_limit, without_count, ratios, images = 0, [], [], 0, 0, [], 0
            for run in sorted(p for p in env.iterdir() if p.is_dir() and p.name.startswith("run_")):
                try:
                    done = json.loads((run / "run_done.json").read_text())
                except (OSError, ValueError):
                    continue
                log = run / "llm_calls.jsonl"
                if done.get("status") != "completed" or not log.is_file():
                    continue
                runs += 1
                with log.open("r", encoding="utf-8", errors="replace") as handle:
                    for line in handle:
                        try:
                            record = json.loads(line)
                        except ValueError:
                            continue
                        if not record.get("ok"):
                            continue
                        p, e = record.get("prompt_tokens"), record.get("eval_tokens")
                        if p is None:
                            without_count += 1
                            continue
                        prompts.append(p)
                        sums.append(p + (e or 0))
                        at_limit += (p + (e or 0)) >= MLES_CTX - 2
                        images += bool(record.get("n_images"))
                        if not record.get("n_images") and record.get("prompt_chars"):
                            ratios.append(record["prompt_chars"] / p)
            if not runs:
                continue
            prompts.sort()
            cut_logs = [scan_server_log(p) for p in sorted(cond.glob(f"ollama_{env.name}_*.log"))]
            groups.append({
                "condition": cond.name, "environment": env.name, "completed_run_folders": runs, "calls_with_token_counts": len(prompts),
                "calls_without_token_counts": without_count, "calls_with_images": images,
                "prompt_tokens": {"median": statistics.median(prompts) if prompts else None,
                                  "p99": prompts[int(0.99 * (len(prompts) - 1))] if prompts else None,
                                  "max": prompts[-1] if prompts else None},
                "prompt_plus_answer_max": max(sums) if sums else None, "calls_at_the_limit": int(at_limit),
                "characters_per_token_text_calls": {"min": min(ratios), "median": statistics.median(ratios)} if ratios else None,
                "server_logs": [{k: log[k] for k in ("file", "cut_lines", "cut_examples", "context_sizes")} for log in cut_logs]})
    return groups


# --------------------------------------------------------------------------- 4. ECPG prompt files
def scan_run(job: tuple) -> dict:
    outputs, env, config, name = job
    folder = Path(outputs) / name
    row = {"env": env, "config": config, "folder": name, "problem": None, "types": {}, "top": [], "vision": None, "video": None}
    prompts = folder / "prompts"
    if not prompts.is_dir():
        row["problem"] = "no prompts folder"
        return row
    sizes = {}
    try:
        for entry in os.scandir(prompts):
            if entry.name.endswith(("_prompt.txt", "_response.txt")):
                try:
                    sizes[entry.name] = entry.stat(follow_symlinks=False).st_size
                except OSError:
                    pass
    except OSError as error:
        row["problem"] = str(error)
        return row
    candidates = []
    for name_, size in sizes.items():
        if not name_.endswith("_prompt.txt"):
            continue
        match = PROMPT_NAME.match(name_)
        kind = match.group("type") if match else "unrecognised name"
        answer = sizes.get(name_[:-len("_prompt.txt")] + "_response.txt")
        t = row["types"].setdefault(kind, {"files": 0, "largest_prompt": 0, "largest_answer": 0, "largest_sum": 0, "no_answer_file": 0})
        t["files"] += 1
        t["largest_prompt"] = max(t["largest_prompt"], size)
        t["largest_answer"] = max(t["largest_answer"], answer or 0)
        t["largest_sum"] = max(t["largest_sum"], size + (answer or 0))
        t["no_answer_file"] += answer is None
        if kind in CODE_TYPES:
            candidates.append((size, size + (answer or 0), kind, name_))
        elif kind == VISION_TYPE and (row["vision"] is None or size > row["vision"][0]):
            row["vision"] = (size, name_)
    keep = set(heapq.nlargest(4, candidates, key=lambda c: c[0])) | set(heapq.nlargest(4, candidates, key=lambda c: c[1]))
    for kind in CODE_TYPES:
        of_kind = [c for c in candidates if c[2] == kind]
        if of_kind:
            keep.add(max(of_kind, key=lambda c: c[0]))
    row["top"] = sorted(keep, reverse=True)
    for sub in ("videos", "video", "."):
        try:
            video = next((e.path for e in os.scandir(folder / sub) if e.name.lower().endswith(".mp4")), None)
        except OSError:
            video = None
        if video:
            row["video"] = video
            break
    return row


def published_runs(replay_file: Path, outputs: str | None) -> tuple:
    doc = json.loads(replay_file.read_text())
    outputs = outputs or doc.get("outputs")
    jobs = [(outputs, g["env"], g["config"], item[0]) for g in doc["groups"] for item in g["used_folders"]]
    return outputs, jobs


# --------------------------------------------------------------------------- model server
class Server:
    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.counter = 0

    def get(self, path: str, timeout: int = 30):
        with urllib.request.urlopen(self.url + path, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def post(self, path: str, payload: dict, timeout: int = 1800) -> tuple:
        request = urllib.request.Request(self.url + path, data=json.dumps(payload).encode("utf-8"),
                                         headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8")), None
        except urllib.error.HTTPError as error:
            return None, f"HTTP {error.code}: {error.read().decode('utf-8', 'replace')[:300]}"
        except Exception as error:  # noqa: BLE001
            return None, f"{type(error).__name__}: {error}"[:300]

    def count(self, model: str, text: str, images: list | None = None, num_ctx: int | None = None) -> dict:
        """Tokens of one prompt as the server counts them; num_ctx None = no context option in the request."""
        self.counter += 1
        payload = {"model": model, "prompt": f"[count {self.counter:06d} {time.time():.3f}]\n{text}", "stream": False,
                   "options": {"num_predict": 1}}
        if num_ctx:
            payload["options"]["num_ctx"] = num_ctx
        if images:
            payload["images"] = images
        data, error = self.post("/api/generate", payload)
        return {"tokens": (data or {}).get("prompt_eval_count"), "error": error, "num_ctx": num_ctx}

    def loaded(self, model: str) -> dict | None:
        try:
            for entry in self.get("/api/ps").get("models", []):
                if entry.get("name") == model or entry.get("model") == model:
                    return {k: entry.get(k) for k in ("name", "size", "size_vram", "context_length") if k in entry}
        except Exception as error:  # noqa: BLE001
            return {"problem": f"{type(error).__name__}: {error}"[:200]}
        return None

    def unload(self, model: str) -> None:
        self.post("/api/generate", {"model": model, "keep_alive": 0}, timeout=120)
        for _ in range(60):
            if self.loaded(model) is None:
                return
            time.sleep(1)


# --------------------------------------------------------------------------- 5. code calls in tokens
def code_calls(server: Server, outputs: str, rows: list) -> dict:
    out = {"model": CODE_MODEL, "self_test": {}, "calls": [], "by_environment": {}}
    sample = "The quick brown fox jumps over the lazy dog. " * 40
    one, two, tiny = server.count(CODE_MODEL, sample, num_ctx=COUNT_CTX), server.count(CODE_MODEL, sample + sample, num_ctx=COUNT_CTX), \
        server.count(CODE_MODEL, "x", num_ctx=COUNT_CTX)
    out["self_test"] = {"text_once": one, "text_twice": two, "one_letter": tiny, "context": server.loaded(CODE_MODEL)}
    overhead = tiny["tokens"] or 0
    by_env = {}
    for row in rows:
        for size, total, kind, name in row["top"]:
            by_env.setdefault(row["env"], []).append((size, total, kind, row["config"], row["folder"], name))
    for env, items in sorted(by_env.items()):
        chosen = set(heapq.nlargest(5, items, key=lambda c: c[0])) | set(heapq.nlargest(5, items, key=lambda c: c[1]))
        for kind in CODE_TYPES:
            of_kind = [c for c in items if c[2] == kind]
            if of_kind:
                chosen.add(max(of_kind, key=lambda c: c[0]))
        for size, total, kind, config, folder, name in sorted(chosen, reverse=True):
            base = Path(outputs) / folder / "prompts"
            prompt, had_header = body_of(str(base / name))
            call = {"env": env, "config": config, "type": kind, "folder": folder, "file": name, "prompt_bytes": size,
                    "header_found": had_header, "frames_marker": "[Video frames attached" in prompt}
            counted = server.count(CODE_MODEL, prompt, num_ctx=COUNT_CTX)
            call["prompt_tokens"], call["problem"] = counted["tokens"], counted["error"]
            answer_file = base / (name[:-len("_prompt.txt")] + "_response.txt")
            if answer_file.is_file():
                answer, _ = body_of(str(answer_file))
                counted = server.count(CODE_MODEL, answer, num_ctx=COUNT_CTX)
                call["answer_tokens"] = None if counted["tokens"] is None else max(0, counted["tokens"] - overhead)
                call["answer_bytes"] = answer_file.stat().st_size
            else:
                call["answer_tokens"] = None
            out["calls"].append(call)
        calls = [c for c in out["calls"] if c["env"] == env and c["prompt_tokens"] is not None]
        if calls:
            sums = [c["prompt_tokens"] + (c["answer_tokens"] or 0) for c in calls]
            out["by_environment"][env] = {
                "calls_counted": len(calls), "largest_prompt_tokens": max(c["prompt_tokens"] for c in calls),
                "largest_prompt_plus_answer_tokens": max(sums),
                "prompts_over_the_window": sum(c["prompt_tokens"] > ECPG_CTX for c in calls),
                "sums_over_the_window": sum(s > ECPG_CTX for s in sums),
                "counts_at_the_counting_limit": sum(c["prompt_tokens"] >= COUNT_CTX - 16 for c in calls)}
    return out


# --------------------------------------------------------------------------- 6. vision calls
def png(width: int, height: int, seed: int) -> bytes:
    """A PNG of the given size (grey gradient with a few blocks); used only when no video can be read."""
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            v = (x * 255 // width + y * 131 // height + seed * 37) % 256
            rows += bytes((v, (v * 3) % 256, 255 - v))
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(rows), 6)) + chunk(b"IEND", b""))


def frames_of(video: str | None, env: str) -> dict:
    """Ten frames the two ways the ECPG code extracts them: spread over the video at its own size, and
    every fifth frame from the start scaled to a width of 480."""
    out = {"video": video, "source": None, "native": [], "wide480": [], "native_size": None, "wide480_size": None, "problem": None}
    try:
        import cv2  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
        if not video:
            raise RuntimeError("no video file found in the run folder")
        capture = cv2.VideoCapture(video)
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or total <= 0:
            raise RuntimeError("the video could not be opened")
        for index in np.linspace(0, total - 1, 10, dtype=int):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if ok:
                out["native_size"] = [int(frame.shape[1]), int(frame.shape[0])]
                out["native"].append(base64.b64encode(cv2.imencode(".png", frame)[1].tobytes()).decode("ascii"))
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        index = 0
        while len(out["wide480"]) < 10:
            ok, frame = capture.read()
            if not ok:
                break
            if index % 5 == 0:
                height = int(round(frame.shape[0] * 480 / frame.shape[1] / 2)) * 2
                small = cv2.resize(frame, (480, height))
                out["wide480_size"] = [480, height]
                out["wide480"].append(base64.b64encode(cv2.imencode(".png", small)[1].tobytes()).decode("ascii"))
            index += 1
        capture.release()
        out["frames_in_video"] = total
        if not out["native"]:
            raise RuntimeError("no frame could be read")
        out["source"] = "stored video"
    except Exception as error:  # noqa: BLE001
        out["problem"] = f"{type(error).__name__}: {error}"[:200]
        width, height = STAND_IN_SIZES.get(env, (480, 480))
        out["source"] = "stand-in frames of the usual render size (no video was read)"
        out["native"] = [base64.b64encode(png(width, height, i)).decode("ascii") for i in range(10)]
        out["native_size"] = [width, height]
        small = int(round(height * 480 / width / 2)) * 2
        out["wide480"] = [base64.b64encode(png(480, small, i)).decode("ascii") for i in range(10)]
        out["wide480_size"] = [480, small]
    return out


def vision_calls(server: Server, outputs: str, eureka: Path, rows: list) -> dict:
    out = {"model": VISION_MODEL, "environments": []}
    per_env = {}
    for row in rows:
        if row["vision"]:
            best = per_env.get(row["env"])
            prefer = row["config"] == "prop"
            if best is None or (prefer and not best[2]) or (prefer == best[2] and row["vision"][0] > best[0]):
                per_env[row["env"]] = (row["vision"][0], row, prefer)
    demos = sorted((eureka / "demos").glob("*.mp4")) if (eureka / "demos").is_dir() else []
    for env, (_, row, _) in sorted(per_env.items()):
        text, _ = body_of(str(Path(outputs) / row["folder"] / "prompts" / row["vision"][1]))
        frames = frames_of(row["video"], env)
        demo = next((str(p) for p in demos if SHORT.get(env, env.lower()) in p.name.lower()), None)
        second = frames_of(demo, env) if demo else None
        entry = {"env": env, "folder": row["folder"], "prompt_file": row["vision"][1], "frames_source": frames["source"],
                 "video": frames["video"], "frames_problem": frames["problem"], "demonstration_video": demo, "variants": []}
        text_only = server.count(VISION_MODEL, text, num_ctx=COUNT_CTX)
        entry["text_tokens"] = text_only["tokens"]
        variants = [("10 frames, own size of the video", frames["native"], frames["native_size"]),
                    ("10 frames, width 480", frames["wide480"], frames["wide480_size"])]
        both = frames["native"] + (second["native"] if second and second["source"] == "stored video" else frames["native"])
        variants.append(("20 frames (run video and demonstration), own size" if second and second["source"] == "stored video"
                         else "20 frames (the 10 of the run video twice), own size", both, frames["native_size"]))
        for label, images, size in variants:
            if not images:
                continue
            variant = {"frames": label, "frame_size": size, "n_frames": len(images), "modes": {}}
            for mode, ctx in (("counted with 16,384", COUNT_CTX), ("with 8,192", ECPG_CTX), ("without a context option", None)):
                server.unload(VISION_MODEL)
                counted = server.count(VISION_MODEL, text, images=images, num_ctx=ctx)
                counted["server_context"] = server.loaded(VISION_MODEL)
                variant["modes"][mode] = counted
            full = variant["modes"]["counted with 16,384"]["tokens"]
            for mode in ("with 8,192", "without a context option"):
                got = variant["modes"][mode]["tokens"]
                variant["modes"][mode]["cut"] = None if full is None or got is None else bool(got < full - 4)
            entry["variants"].append(variant)
        server.unload(VISION_MODEL)
        out["environments"].append(entry)
    return out


# --------------------------------------------------------------------------- report
def report(doc: dict) -> None:
    say("=" * 100)
    say(f"CONTEXT-WINDOW CHECK   {doc['written']}   node {doc['node']}")
    say("=" * 100)
    code = doc["code"]
    say(f"\n1. THE CODE THAT RAN ({code['folder']})" + (f": {code['problem']}" if code["problem"] else ""))
    for entry in code["python"]:
        say(f"  {entry['file']} (modified {entry['modified']})")
        for number, line in entry["lines"]:
            say(f"      {number:>5}: {line}")
        if entry["more"]:
            say(f"      ... and {entry['more']} more lines")
    say("  Launch scripts, lines that start the model server or set its variables:")
    for entry in code["scripts"][:25]:
        for number, line in entry["lines"][:4]:
            say(f"      {entry['file']} ({entry['modified']}) {number}: {line}")
    if len(code["scripts"]) > 25:
        say(f"      ... and {len(code['scripts']) - 25} older scripts (all are in the JSON file)")
    if not code["scripts"]:
        say("      none found")

    for name, title in (("campaign_period", "last modified 1 Dec 2025 to 15 May 2026, or kept inside a run folder"),
                        ("other_dates", "any other date")):
        marks = (doc.get("job_log_markers") or {}).get(name)
        if not marks:
            continue
        say(f"  What the text logs of the ECPG jobs print about the vision path, files {title}: "
            f"{marks['files_found']} found, {marks['files_read']} read (first 3 MB of each), {marks['files_with_a_marker']} with one of these lines")
        for key, values in marks["markers"].items():
            shown = ", ".join(f"'{v}' x {n:,}" for v, n in sorted(values.items(), key=lambda kv: -kv[1])[:6]) or "not found"
            say(f"      {key:<46} {shown}" + (f"   (first in {marks['first_file'][key]})" if key in marks["first_file"] else ""))

    say("\n2. MODEL-SERVER LOGS KEPT ON DISK (lines that mention a cut prompt; context sizes seen)")
    if not doc["server_logs"]:
        say("  none found")
    for log in doc["server_logs"]:
        say(f"  {log['file']}  {log['bytes'] / 1e6:.1f} MB, modified {log['modified']}: {log['cut_lines']} lines with 'truncat', "
            f"context sizes {log['context_sizes'] or 'none'}" + ("" if log.get("read_whole", True) else " (first 600 MB read)"))
        for line in log["cut_examples"]:
            say(f"      {line}")

    say(f"\n3. MLES CALL LOGS (context {MLES_CTX:,})")
    say(f"  {'cond':<5}{'environment':<16}{'runs':>5}{'calls':>9}{'prompt tokens: median':>23}{'99%':>8}{'max':>8}"
        f"{'prompt+answer max':>19}{'at the limit':>14}{'no count':>10}")
    for g in doc["mles"]:
        p = g["prompt_tokens"]
        if p["max"] is None:
            say(f"  {g['condition']:<5}{g['environment']:<16}{g['completed_run_folders']:>5}{0:>9}   no call with a token count"
                f" ({g['calls_without_token_counts']} without)")
            continue
        say(f"  {g['condition']:<5}{g['environment']:<16}{g['completed_run_folders']:>5}{g['calls_with_token_counts']:>9,}"
            f"{p['median']:>23,.0f}{p['p99']:>8,}{p['max']:>8,}{g['prompt_plus_answer_max']:>19,}{g['calls_at_the_limit']:>14}"
            f"{g['calls_without_token_counts']:>10}")
        for log in g["server_logs"]:
            say(f"        server log {Path(log['file']).name}: {log['cut_lines']} lines with 'truncat', context sizes {log['context_sizes'] or 'none'}")
    if not doc["mles"]:
        say("  no completed run with a call log was found")

    ecpg = doc["ecpg"]
    say(f"\n4. ECPG PUBLISHED RUNS, PROMPT FILES IN BYTES ({ecpg['folders_read']} of {ecpg['folders_listed']} folders read)")
    say(f"  {'environment':<16}{'config':<9}{'runs':>5}  " + "  ".join(f"{k:>22}" for k in CODE_TYPES + (VISION_TYPE,)))
    say(f"  {'':<16}{'':<9}{'':>5}  " + "  ".join(f"{'files / largest prompt':>22}" for _ in CODE_TYPES + (VISION_TYPE,)))
    for key, g in sorted(ecpg["groups"].items()):
        env, config = key.split("|")
        cells = []
        for kind in CODE_TYPES + (VISION_TYPE,):
            t = g["types"].get(kind)
            cells.append(f"{'-':>22}" if not t else f"{t['files']:>10,} /{t['largest_prompt']:>10,}")
        say(f"  {env:<16}{config:<9}{g['runs']:>5}  " + "  ".join(cells))
    if ecpg["problems"]:
        say(f"  folders with a problem: {len(ecpg['problems'])}, first: {ecpg['problems'][:3]}")
    if ecpg["unrecognised_types"]:
        say(f"  prompt files of other kinds: {ecpg['unrecognised_types']}")

    calls = doc.get("code_calls")
    say(f"\n5. ECPG CODE CALLS IN TOKENS ({CODE_MODEL}, window {ECPG_CTX:,})")
    if not calls:
        say(f"  not done: {doc.get('code_calls_problem') or 'no model server'}")
    else:
        t = calls["self_test"]
        say(f"  Self-test of the counting: a text once {t['text_once']['tokens']}, twice {t['text_twice']['tokens']}, one letter "
            f"{t['one_letter']['tokens']} tokens; server context while counting: {t['context']}")
        say(f"  {'environment':<16}{'config':<9}{'type':<22}{'prompt':>8}{'answer':>8}{'sum':>8}  file")
        for c in calls["calls"]:
            total = None if c["prompt_tokens"] is None else c["prompt_tokens"] + (c["answer_tokens"] or 0)
            flag = "" if total is None else ("  PROMPT OVER THE WINDOW" if c["prompt_tokens"] > ECPG_CTX else "  SUM OVER THE WINDOW" if total > ECPG_CTX else "")
            say(f"  {c['env']:<16}{c['config']:<9}{c['type']:<22}{str(c['prompt_tokens']):>8}{str(c['answer_tokens']):>8}{str(total):>8}  "
                f"{c['folder']}/{c['file']}{flag}{'  [frames marker in the prompt]' if c['frames_marker'] else ''}"
                f"{'  ' + c['problem'] if c['problem'] else ''}")
        for env, s in sorted(calls["by_environment"].items()):
            say(f"  {env}: largest prompt {s['largest_prompt_tokens']:,} tokens, largest prompt plus saved answer "
                f"{s['largest_prompt_plus_answer_tokens']:,}; prompts over {ECPG_CTX:,}: {s['prompts_over_the_window']}, "
                f"sums over: {s['sums_over_the_window']} (of {s['calls_counted']} calls counted, the largest of the environment)")
        say("  The saved answer is the cleaned code, so the answer tokens are a lower limit of what the model wrote.")

    vision = doc.get("vision_calls")
    say(f"\n6. VISION CALLS ({VISION_MODEL})")
    if not vision:
        say(f"  not done: {doc.get('vision_calls_problem') or 'no model server'}")
    else:
        say(f"  server version {doc.get('server_version')}, GPU {doc.get('gpu')}")
        for e in vision["environments"]:
            say(f"  {e['env']}: frames from {e['frames_source']}" + (f" ({e['frames_problem']})" if e["frames_problem"] else "")
                + f"; prompt text {e['text_tokens']} tokens; demonstration video: {e['demonstration_video'] or 'none found'}")
            for v in e["variants"]:
                m = v["modes"]
                def cell(mode):
                    x = m[mode]
                    ctx = (x.get("server_context") or {}).get("context_length")
                    cut = {True: "CUT", False: "whole", None: "?"}[x.get("cut")] if "cut" in x else ""
                    return f"{x['tokens']} tokens (server context {ctx}) {cut}" + (f" [{x['error']}]" if x["error"] else "")
                say(f"      {v['frames']}, {v['frame_size']}:")
                for mode in ("counted with 16,384", "with 8,192", "without a context option"):
                    say(f"          {mode:<26} {cell(mode)}")
    log = doc.get("this_server_log")
    if log:
        say(f"\n  Log of the model server of this job: {log['cut_lines']} lines with 'truncat', context sizes {log['context_sizes'] or 'none'}")
        for line in log["cut_examples"]:
            say(f"      {line}")
    say(f"\nWritten: {doc['output']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", default=str(ROOT), help="the MLES folder (default: the one that holds this script)")
    parser.add_argument("--eureka", default="/mnt/share/raphael/EUREKA", help="the folder of the ECPG code that ran")
    parser.add_argument("--outputs", default=None, help="the ECPG run folders (default: the one named in the selection replay)")
    parser.add_argument("--log-folders", default="/mnt/share/raphael,/mnt/share/raphael/EUREKA,/mnt/share/raphael/EUREKA/logs",
                        help="folders searched for model-server logs of the ECPG campaigns, separated by commas")
    parser.add_argument("--ollama-url", default=None, help="model server for parts 5 and 6")
    parser.add_argument("--server-log", default=None, help="log file of the model server started for this job")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = Path(args.root)
    analysis = root / "logs" / "campaign" / "analysis"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    doc = {"written": stamp, "node": platform.node(), "python": platform.python_version()}

    doc["code"] = code_that_ran(Path(args.eureka))
    doc["server_logs"] = server_logs([Path(p) for p in args.log_folders.split(",") if p], [])
    doc["mles"] = mles_calls(root / "logs" / "campaign")

    replays = sorted(analysis.glob("ecpg_selection_replay_*.json"))
    if not replays:
        raise SystemExit(f"No ecpg_selection_replay_*.json under {analysis}.")
    outputs, jobs = published_runs(replays[-1], args.outputs)
    say(f"Reading the prompt folders of {len(jobs)} published ECPG runs under {outputs} ...")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(scan_run, jobs))
    groups, other = {}, {}
    for row in rows:
        if row["problem"]:
            continue
        g = groups.setdefault(f"{row['env']}|{row['config']}", {"runs": 0, "types": {}})
        g["runs"] += 1
        for kind, t in row["types"].items():
            if kind not in CODE_TYPES + (VISION_TYPE,):
                other[kind] = other.get(kind, 0) + t["files"]
            s = g["types"].setdefault(kind, {"files": 0, "largest_prompt": 0, "largest_answer": 0, "largest_sum": 0, "no_answer_file": 0})
            s["files"] += t["files"]
            s["no_answer_file"] += t["no_answer_file"]
            for field in ("largest_prompt", "largest_answer", "largest_sum"):
                s[field] = max(s[field], t[field])
    sample, taken = [], {}
    for row in rows:                      # up to three run folders per configuration
        key = (row["env"], row["config"])
        if row["problem"] is None and taken.get(key, 0) < 3:
            taken[key] = taken.get(key, 0) + 1
            sample.append(Path(outputs) / row["folder"])
    eureka = Path(args.eureka)
    doc["job_log_markers"] = job_log_markers([eureka, eureka / "logs", eureka / "slurm_logs", eureka.parent], sample)
    doc["ecpg"] = {"replay_file": replays[-1].name, "outputs": outputs, "folders_listed": len(jobs),
                   "folders_read": sum(r["problem"] is None for r in rows), "groups": groups, "unrecognised_types": other,
                   "problems": [(r["folder"], r["problem"]) for r in rows if r["problem"]]}

    if args.ollama_url:
        server = Server(args.ollama_url)
        try:
            doc["server_version"] = server.get("/api/version").get("version")
        except Exception as error:  # noqa: BLE001
            doc["server_version"] = f"not reachable: {type(error).__name__}: {error}"[:200]
        try:
            doc["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                        capture_output=True, text=True, timeout=30).stdout.strip().replace("\n", "; ")
        except Exception as error:  # noqa: BLE001
            doc["gpu"] = f"not read ({type(error).__name__})"
        if not str(doc["server_version"]).startswith("not reachable"):
            good = [r for r in rows if r["problem"] is None]
            say(f"Counting the largest code prompts with {CODE_MODEL} ...")
            try:
                doc["code_calls"] = code_calls(server, outputs, good)
            except Exception as error:  # noqa: BLE001  (parts 1 to 4 must still be written)
                doc["code_calls_problem"] = f"{type(error).__name__}: {error}"[:300]
            server.unload(CODE_MODEL)
            say(f"Sending the vision requests to {VISION_MODEL} ...")
            try:
                doc["vision_calls"] = vision_calls(server, outputs, Path(args.eureka), good)
            except Exception as error:  # noqa: BLE001
                doc["vision_calls_problem"] = f"{type(error).__name__}: {error}"[:300]
    if args.server_log and Path(args.server_log).is_file():
        doc["this_server_log"] = scan_server_log(Path(args.server_log))

    analysis.mkdir(parents=True, exist_ok=True)
    target = analysis / f"context_window_check_{stamp}.json"
    doc["output"] = str(target)
    target.write_text(json.dumps(doc, indent=1) + "\n")
    report(doc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
