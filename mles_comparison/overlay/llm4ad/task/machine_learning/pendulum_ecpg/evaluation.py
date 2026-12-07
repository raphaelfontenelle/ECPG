"""Pendulum-v1 evaluator for MLES under the ECPG evaluation protocol.

The LLM4AD pendulum task is an EoH-era evaluator: legacy ``gym``, unseeded
resets, five episodes, a 500-step limit and an error-based fitness. None of
that matches the thesis protocol, so this module rebuilds the task for MLES:

* fitness = median episode return over 21 episodes on seeds 42 + i, raw
  Gymnasium reward, returned to MLES as ``'score'``;
* 200-step episodes (the Gymnasium default, used by ECPG);
* behavioral evidence as a time-series figure of the worst episode (angle,
  angular velocity, torque), returned as ``'image'``;
* every evaluation persisted to JSON Lines with the 21 raw returns, the
  median, the seeds, the wall-clock time and the SHA-1 of the program.

Programs are built on the template of ``pendulum_ecpg/template.py``: the LLM4AD
function and docstring unchanged (so prompts stay theirs) under a preface of math
and numpy imports. Prompts show only the function, never the preface; the safety
net below covers names the preface misses and records them as ``rescued_names``.

Policy interface (unchanged from the LLM4AD template):
``choose_action(cos_theta, sin_theta, angular_velocity, last_action) -> torque``
with the torque clipped to the environment range [-2, 2].
"""

from __future__ import annotations

import base64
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
from llm4ad.task.machine_learning.pendulum_ecpg.template import task_description, template_program  # noqa: E402

__all__ = ["PendulumECPGEvaluation", "thesis_seeds", "heldout_seeds", "SAFETY_NET_NAMES"]

ENV_ID = "Pendulum-v1"
EVALUATION_SEEDS = tuple(range(42, 42 + 21))
HELDOUT_SEEDS = tuple(range(100, 100 + 21))
TORQUE_LIMIT = 2.0
SAMPLE_EVERY = 10  # steps between textual observation samples

NON_IMAGE_EXPLANATION = (
    "The execution result is a list of 4-dimensional vectors sampled every 10 steps during the "
    "episode: cos(theta), sin(theta), the angular velocity in rad/s, and the torque applied at that "
    "step in N*m. theta = 0 is the upright position. The episode return is the sum of the Gymnasium "
    "rewards, -(theta^2 + 0.1*theta_dot^2 + 0.001*torque^2) per step, so 0 is the best possible value."
)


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


class PendulumECPGEvaluation(Evaluation):
    """Pendulum-v1 under the ECPG protocol, for use as an MLES ``evaluation``."""

    def __init__(
        self,
        whocall: str = "mles",
        max_steps: int = 200,
        timeout_seconds: int = 600,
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
        self.non_image_representation_explanation = NON_IMAGE_EXPLANATION
        self.render_evidence = (whocall == "mles") if render_evidence is None else bool(render_evidence)

        self._mode = kwargs.get("run_mode", "Training")
        self.instance_set = kwargs.get("instance_set") or thesis_seeds()
        self.ins_to_be_solve_set = kwargs.get("ins_to_be_solve_set") or heldout_seeds()
        self.instance_id_set = tuple(self.instance_set.keys())
        self.to_be_solve_instance_id_set = tuple(self.ins_to_be_solve_set.keys())
        self.instance_feature: Dict[int, Any] = {}
        self.to_be_solve_ins_feature: Dict[int, Any] = {}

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
    def evaluate_program(self, program_str: str, callable_func, **kwargs) -> Any | None:
        self._local.program_str = program_str
        self._local.rescued = _rescued_names(program_str)
        _inject_common_globals(callable_func)
        return self.evaluate(callable_func, kwargs.get("ins_to_be_evaluated_id"), kwargs.get("training_mode", True))

    # ------------------------------------------------------------------ #
    def evaluate(self, action_select, ins_to_be_evaluated_id: Set | List | None = None,
                 training_mode: bool = True) -> Optional[dict]:
        instance_set = self.instance_set if training_mode else self.ins_to_be_solve_set
        ids = sorted(ins_to_be_evaluated_id or instance_set.keys())

        started = time.time()
        returns: Dict[int, float] = {}
        outcomes: Dict[int, dict] = {}
        failed_seeds: List[int] = []
        failures: List[dict] = []

        for ins_id in ids:
            seed = instance_set[ins_id]
            info = self.evaluate_single(action_select, seed)
            if info is None or "error" in info:
                failed_seeds.append(seed)
                failures.append({"seed": seed, "error": (info or {}).get("error", "unknown")})
                continue
            returns[ins_id] = info["episode_return"]
            outcomes[ins_id] = info

        if failed_seeds or not returns:
            self._persist(program_str=self._program_str(), seeds=[instance_set[i] for i in ids],
                          returns=None, elapsed=time.time() - started, training_mode=training_mode,
                          failed_seeds=failed_seeds, failures=failures)
            return None

        ordered = [returns[i] for i in ids]
        median_return = float(np.median(ordered))
        worst_id = min(returns, key=returns.get)
        self._persist(program_str=self._program_str(), seeds=[instance_set[i] for i in ids],
                      returns=ordered, elapsed=time.time() - started, training_mode=training_mode,
                      failed_seeds=[], failures=[])

        if self.whocall != "mles":
            return median_return

        image64 = self._encode_evidence(outcomes[worst_id], median_return) if self.render_evidence else ""
        return {
            "score": median_return,
            "image": image64,
            "observation": str(outcomes[worst_id]["observations"]),
            "Test result": {
                "Median Return": median_return,
                "Mean Return": float(np.mean(ordered)),
                "Min Return": float(np.min(ordered)),
                "Max Return": float(np.max(ordered)),
                "Fast swing-ups (return > -150)": int(sum(r > -150 for r in ordered)),
            },
            "all_ins_performance": {i: {"score": returns[i], "evaluate_time": outcomes[i]["evaluate_time"]}
                                    for i in ids},
            "list_performance": ordered,
        }

    # ------------------------------------------------------------------ #
    def evaluate_single(self, action_select, env_seed: int = 42) -> Optional[dict]:
        started = time.time()
        _np_state, _py_state = np.random.get_state(), random.getstate()
        np.random.seed(env_seed); random.seed(env_seed)   # reproducible even if the policy draws random numbers
        env = gym.make(self.env_name)
        try:
            observation, _ = env.reset(seed=env_seed)
            last_torque = 0.0
            episode_return = 0.0
            angles, velocities, torques, samples = [], [], [], []
            for i in range(1, self.env_max_episode_steps + 1):
                raw = action_select(float(observation[0]), float(observation[1]),
                                    float(observation[2]), last_torque)
                torque = float(np.asarray(raw, dtype=float).reshape(-1)[0])
                if not np.isfinite(torque):
                    raise ValueError(f"policy returned a non-finite torque {raw!r}")
                torque = float(np.clip(torque, -TORQUE_LIMIT, TORQUE_LIMIT))
                observation, reward, terminated, truncated, _ = env.step(np.array([torque], dtype=np.float32))
                episode_return += float(reward)
                last_torque = torque
                angles.append(float(np.degrees(np.arctan2(observation[1], observation[0]))))
                velocities.append(float(observation[2]))
                torques.append(torque)
                if i % SAMPLE_EVERY == 0:
                    samples.append(f"[{observation[0]:.3f}, {observation[1]:.3f}, {observation[2]:.3f}, {torque:.3f}]")
                if terminated or truncated:
                    break
            return {
                "episode_return": episode_return,
                "steps": i,
                "seed": env_seed,
                "angles_deg": angles,
                "velocities": velocities,
                "torques": torques,
                "observations": samples,
                "final_abs_angle_deg": float(np.mean(np.abs(angles[-50:]))),
                "evaluate_time": time.time() - started,
            }
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"[:200]}
        finally:
            np.random.set_state(_np_state); random.setstate(_py_state)
            env.close()

    # ------------------------------------------------------------------ #
    def _encode_evidence(self, outcome: dict, score: float) -> str:
        t = np.arange(1, len(outcome["angles_deg"]) + 1) * 0.05
        fig, axes = plt.subplots(3, 1, figsize=(6.4, 6.4), sharex=True)
        axes[0].plot(t, outcome["angles_deg"], lw=1.4)
        axes[0].axhline(0, color="gray", lw=0.8, ls="--")
        axes[0].set_ylabel("angle (deg)\n0 = upright")
        axes[1].plot(t, outcome["velocities"], lw=1.4, color="tab:orange")
        axes[1].set_ylabel("angular velocity\n(rad/s)")
        axes[2].step(t, outcome["torques"], lw=1.2, color="tab:green", where="post")
        axes[2].set_ylabel("torque (N m)")
        axes[2].set_xlabel("time (s)")
        axes[2].set_ylim(-TORQUE_LIMIT * 1.1, TORQUE_LIMIT * 1.1)
        fig.suptitle(f"Worst of {len(self.instance_set)} episodes (seed {outcome['seed']}): "
                     f"return {outcome['episode_return']:.1f}\nPolicy median return: {score:.1f} | "
                     f"mean |angle| over last 2.5 s: {outcome['final_abs_angle_deg']:.2f} deg", fontsize=9)
        fig.tight_layout()
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=100)
        plt.close(fig)
        buffer.seek(0)
        return base64.b64encode(buffer.read()).decode("utf-8")

    # ------------------------------------------------------------------ #
    def _program_str(self) -> str:
        return getattr(self._local, "program_str", "")

    def _persist(self, *, program_str: str, seeds: List[int], returns: Optional[List[float]],
                 elapsed: float, training_mode: bool, failed_seeds: List[int],
                 failures: Optional[List[dict]] = None) -> None:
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
