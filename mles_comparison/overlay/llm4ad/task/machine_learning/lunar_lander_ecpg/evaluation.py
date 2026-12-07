"""LunarLander-v3 evaluator for MLES under the ECPG evaluation protocol.

Purpose
-------
Make the MLES search optimize exactly the quantity the ECPG search optimizes,
so that a comparison between the two methods isolates the search design and
not incidental differences in task definition:

* fitness = median episode return over 21 episodes on seeds 42 + i
  (the thesis protocol), returned to MLES as ``'score'``;
* full-length episodes (Gymnasium's 1000-step limit), not the 200-step cut of
  the original MLES moon_lander task;
* raw Gymnasium reward only, no fuel or success-rate reweighting;
* every evaluation is persisted to a JSON Lines file with the 21 raw returns,
  the median, the seeds, the wall-clock time and a hash of the evaluated
  program, so the campaign can be audited and recomputed afterwards.

The behavioral evidence that drives the multimodal operators is preserved:
the trajectory canvas of the worst-return episode is rendered and returned as
``'image'``, exactly as in the original task.

Policy interface
----------------
The policy is the MLES one, ``choose_action(s, last_action, s_pre) -> int``,
taken from the original moon_lander template so that prompts are identical to
the authors' and the comparison does not alter their method.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import random
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import gymnasium as gym
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from llm4ad.base import Evaluation  # noqa: E402
from llm4ad.task.machine_learning.lunar_lander_ecpg.template import (  # noqa: E402
    non_image_representation_explanation,
    task_description,
    template_program,
)

__all__ = ["LunarLanderECPGEvaluation", "thesis_seeds", "heldout_seeds", "SAFETY_NET_NAMES"]

ENV_ID = "LunarLander-v3"
EVALUATION_SEEDS = tuple(range(42, 42 + 21))   # thesis evaluation block
HELDOUT_SEEDS = tuple(range(100, 100 + 21))    # Appendix B held-out block
VALID_ACTIONS = (0, 1, 2, 3)
RENDER_EVERY = 10  # frames composed into the evidence canvas


def thesis_seeds() -> Dict[int, int]:
    return {i: s for i, s in enumerate(EVALUATION_SEEDS)}


def heldout_seeds() -> Dict[int, int]:
    return {i: s for i, s in enumerate(HELDOUT_SEEDS)}


import math as _math

_MATH_NAMES = ("atan2", "atan", "asin", "acos", "sin", "cos", "tan", "sqrt", "exp", "log",
               "tanh", "pi", "fabs", "copysign", "floor", "ceil", "hypot", "degrees", "radians")

SAFETY_NET_NAMES = _MATH_NAMES + ("sign", "clip", "math", "np")


def _rescued_names(program: str) -> list:
    """Names the safety net must have supplied: used in the program but never imported by it."""
    import_lines = "\n".join(l for l in program.splitlines() if l.lstrip().startswith(("import ", "from ")))
    rescued = []
    for name in _MATH_NAMES + ("sign", "clip"):
        used = re.search(rf"(?<![\w.]){name}\s*\(", program) or (name == "pi" and re.search(r"(?<![\w.])pi(?![\w(])", program))
        if used and not re.search(rf"\b{name}\b", import_lines):
            rescued.append(name)
    if re.search(r"(?<![\w.])math\.", program) and "import math" not in import_lines:
        rescued.append("math")
    if re.search(r"(?<![\w.])np\.", program) and "import numpy as np" not in import_lines:
        rescued.append("np")
    return rescued


def _inject_common_globals(func) -> None:
    """Make math/numpy available to generated code that forgot to import them."""
    g = getattr(func, "__globals__", None)
    if not isinstance(g, dict):
        return
    g.setdefault("math", _math)
    g.setdefault("np", np)
    for name in _MATH_NAMES:
        g.setdefault(name, getattr(_math, name))
    g.setdefault("sign", np.sign)
    g.setdefault("clip", np.clip)


class LunarLanderECPGEvaluation(Evaluation):
    """LunarLander-v3 under the ECPG protocol, for use as an MLES ``evaluation``."""

    def __init__(
        self,
        whocall: str = "mles",
        max_steps: int = 1000,
        timeout_seconds: int = 900,
        records_path: Optional[str] = None,
        programs_dir: Optional[str] = None,
        render_evidence: Optional[bool] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            template_program=template_program,
            task_description=task_description,
            use_numba_accelerate=False,
            timeout_seconds=timeout_seconds,
        )
        self.whocall = whocall
        self.env_name = ENV_ID
        self.env_max_episode_steps = int(max_steps)
        self.final_objective_score = kwargs.get("objective_value", 1e9)  # unreachable: no early stop
        self.non_image_representation_explanation = non_image_representation_explanation
        self.render_evidence = (whocall == "mles") if render_evidence is None else bool(render_evidence)

        # Instance sets: thesis seeds for the search, held-out seeds for 'Using' mode.
        self._mode = kwargs.get("run_mode", "Training")
        self.instance_set = kwargs.get("instance_set") or thesis_seeds()
        self.ins_to_be_solve_set = kwargs.get("ins_to_be_solve_set") or heldout_seeds()
        self.instance_id_set = tuple(self.instance_set.keys())
        self.to_be_solve_instance_id_set = tuple(self.ins_to_be_solve_set.keys())
        self.instance_feature: Dict[int, Any] = {}
        self.to_be_solve_ins_feature: Dict[int, Any] = {}

        # Persistence.
        self.records_path = Path(records_path) if records_path else None
        self.programs_dir = Path(programs_dir) if programs_dir else None
        if self.records_path:
            self.records_path.parent.mkdir(parents=True, exist_ok=True)
        if self.programs_dir:
            self.programs_dir.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._local = threading.local()
        self._evaluation_counter = 0

    # ------------------------------------------------------------------ #
    # Entry point used by the LLM4AD engine
    # ------------------------------------------------------------------ #
    def evaluate_program(self, program_str: str, callable_func, **kwargs) -> Any | None:
        self._local.program_str = program_str
        self._local.rescued = _rescued_names(program_str)
        _inject_common_globals(callable_func)
        ins_ids = kwargs.get("ins_to_be_evaluated_id", None)
        training_mode = kwargs.get("training_mode", True)
        return self.evaluate(callable_func, ins_ids, training_mode)

    # ------------------------------------------------------------------ #
    # Aggregation over the 21 seeds
    # ------------------------------------------------------------------ #
    def evaluate(self, action_select, ins_to_be_evaluated_id: Set | List | None = None,
                 training_mode: bool = True) -> Optional[dict]:
        instance_set = self.instance_set if training_mode else self.ins_to_be_solve_set
        ids = sorted(ins_to_be_evaluated_id or instance_set.keys())

        started = time.time()
        returns: Dict[int, float] = {}
        steps: Dict[int, int] = {}
        outcomes: Dict[int, dict] = {}
        canvases: Dict[int, np.ndarray] = {}
        failed_seeds: List[int] = []
        failures: List[dict] = []

        for ins_id in ids:
            seed = instance_set[ins_id]
            result = self.evaluate_single(action_select, seed)
            if result is None or isinstance(result, dict):   # failure returns a dict with "error"
                failed_seeds.append(seed)
                failures.append({"seed": seed, "error": (result or {}).get("error", "unknown")})
                continue
            info, canvas = result
            returns[ins_id] = info["episode_return"]
            steps[ins_id] = info["steps"]
            outcomes[ins_id] = info
            canvases[ins_id] = canvas

        # ECPG protocol: a policy that fails on any episode is invalid.
        if failed_seeds or not returns:
            self._persist(program_str=self._program_str(), seeds=[instance_set[i] for i in ids],
                          returns=None, steps=None, elapsed=time.time() - started,
                          training_mode=training_mode, failed_seeds=failed_seeds, failures=failures)
            return None

        ordered = [returns[i] for i in ids]
        median_return = float(np.median(ordered))
        worst_id = min(returns, key=returns.get)
        elapsed = time.time() - started

        self._persist(program_str=self._program_str(), seeds=[instance_set[i] for i in ids],
                      returns=ordered, steps=[steps[i] for i in ids], elapsed=elapsed,
                      training_mode=training_mode, failed_seeds=[], failures=[])

        if self.whocall != "mles":
            return median_return

        image64 = self._encode_evidence(canvases.get(worst_id), median_return, outcomes[worst_id]) \
            if self.render_evidence else ""
        return {
            "score": median_return,                      # REQUIRED by MLES
            "image": image64,                            # REQUIRED by MLES
            "observation": str(outcomes[worst_id]["observations"]),
            "Test result": {
                "Median Return": median_return,
                "Mean Return": float(np.mean(ordered)),
                "Min Return": float(np.min(ordered)),
                "Max Return": float(np.max(ordered)),
                "Landed (return >= 200)": int(sum(r >= 200 for r in ordered)),
            },
            "all_ins_performance": {i: {"score": returns[i], "evaluate_time": outcomes[i]["evaluate_time"]}
                                    for i in ids},
            "list_performance": ordered,
        }

    # ------------------------------------------------------------------ #
    # One episode
    # ------------------------------------------------------------------ #
    def evaluate_single(self, action_select, env_seed: int = 42):
        started = time.time()
        _np_state, _py_state = np.random.get_state(), random.getstate()
        np.random.seed(env_seed); random.seed(env_seed)   # reproducible even if the policy draws random numbers
        env = gym.make(self.env_name, render_mode="rgb_array" if self.render_evidence else None)
        canvas = np.zeros((400, 600, 3), dtype=np.float32) if self.render_evidence else None
        observations: List[str] = []
        try:
            observation, _ = env.reset(seed=env_seed)
            action = 0
            episode_return = 0.0
            pre_observation = copy.deepcopy(observation)
            # The original MLES task takes one no-op step before the policy acts; kept for fidelity.
            observation, reward, terminated, truncated, _ = env.step(action)
            episode_return += float(reward)

            since_render = 0
            for i in range(1, self.env_max_episode_steps + 1):
                raw_action = action_select(observation, action, pre_observation)
                action = int(raw_action)
                if action not in VALID_ACTIONS:
                    raise ValueError(f"policy returned invalid action {raw_action!r}")
                pre_observation = copy.deepcopy(observation)
                observation, reward, terminated, truncated, _ = env.step(action)
                episode_return += float(reward)
                since_render += 1

                last = terminated or truncated or i == self.env_max_episode_steps
                if self.render_evidence and (since_render >= RENDER_EVERY or last):
                    frame = env.render()
                    mask = np.any(frame != [0, 0, 0], axis=-1)
                    alpha = min(i / self.env_max_episode_steps, 1.0)
                    canvas[mask] = canvas[mask] * (1 - alpha) + frame[mask] * alpha
                    observations.append("[" + ", ".join(f"{x:.3f}" for x in observation) + "]")
                    since_render = 0
                if last:
                    break
            info = {
                "episode_return": episode_return,
                "steps": i,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "observations": observations,
                "evaluate_time": time.time() - started,
            }
            return info, canvas
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"[:200]}
        finally:
            np.random.set_state(_np_state); random.setstate(_py_state)
            env.close()

    # ------------------------------------------------------------------ #
    # Behavioral evidence image
    # ------------------------------------------------------------------ #
    def _encode_evidence(self, canvas: Optional[np.ndarray], score: float, outcome: dict) -> str:
        if canvas is None:
            return ""
        if outcome["terminated"] and outcome["episode_return"] >= 200:
            state = "Landed safely"
        elif outcome["terminated"]:
            state = "Crashed or came to rest off target"
        else:
            state = "Did not land within the step limit"
        buffer = io.BytesIO()
        fig = plt.figure()
        plt.imshow(canvas.astype(np.uint8))
        plt.title(f"Worst of {len(self.instance_set)} episodes, {outcome['steps']} steps\n"
                  f"Policy median return: {score:.2f} | Final state: {state}")
        plt.axis("off")
        plt.savefig(buffer, format="png")
        plt.close(fig)
        buffer.seek(0)
        return base64.b64encode(buffer.read()).decode("utf-8")

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def _program_str(self) -> str:
        return getattr(self._local, "program_str", "")

    def _persist(self, *, program_str: str, seeds: List[int], returns: Optional[List[float]],
                 steps: Optional[List[int]], elapsed: float, training_mode: bool,
                 failed_seeds: List[int], failures: Optional[List[dict]] = None) -> None:
        if not self.records_path:
            return
        digest = hashlib.sha1(program_str.encode("utf-8")).hexdigest() if program_str else None
        record = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "mode": "training" if training_mode else "using",
            "program_sha1": digest,
            "rescued_names": getattr(self._local, "rescued", []),
            "seeds": seeds,
            "returns": returns,
            "median_return": float(np.median(returns)) if returns else None,
            "steps": steps,
            "failed_seeds": failed_seeds,
            "failures": failures or [],
            "eval_seconds": round(elapsed, 3),
            "max_steps": self.env_max_episode_steps,
        }
        with self._write_lock:
            self._evaluation_counter += 1
            record["evaluation_index"] = self._evaluation_counter
            with self.records_path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            if self.programs_dir and digest and program_str:
                target = self.programs_dir / f"{digest}.py"
                if not target.exists():
                    target.write_text(program_str)
