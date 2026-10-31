#!/usr/bin/env python3
"""Paired ablation of the integral action in the discovered Pendulum-v1 policy.

Section 5.8.1 of the thesis argues that the integral accumulator of the
discovered controller acts as a slowly varying bias rather than as a corrective
term: its closed-loop eigenvalue is so close to one that the associated mode
barely moves within a 200 step episode. This script tests that reading
empirically by running the same policy twice on every initial condition, once
unchanged and once with the integral gain set to zero, and comparing both the
episode return and the residual angle.

Protocol
--------
Environment   Pendulum-v1 (Gymnasium), 200 steps per episode.
Seeds         1000 to 2049, giving 1050 paired episodes. These seeds are
              disjoint from the evaluation seeds (42+i) and from the held-out
              seeds (100+i) used elsewhere in the thesis.
Instances     A fresh policy object is constructed before every episode, so no
              controller state carries over between episodes.
Pairing       Both variants of a pair see the same initial condition, because
              the environment is reset with the same seed for each.
Variant       Identical policy with the integral gain forced to zero.
Actions       Clipped to the action range of the environment.
Metrics       Episode return, and the residual angle, defined as the mean of
              |theta| over the final 100 steps (5 s) expressed in degrees.

Usage
-----
    python3 analysis/integral_term_ablation.py

Paths are resolved relative to the repository root, so the script runs from any
working directory. Both may be overridden:

    python3 analysis/integral_term_ablation.py --policy PATH --output PATH

The run takes a few minutes and is deterministic: the environment is seeded per
episode and the policy itself draws no random numbers.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

try:
    import gymnasium as gym
except ImportError:  # pragma: no cover
    sys.exit("gymnasium is required: pip install 'gymnasium[mujoco]'")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POLICY = REPO_ROOT / "policies" / "Pendulum-v1" / "gen29_pop19_iter2_policy.py"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "integral_term_ablation.json"

ENV_ID = "Pendulum-v1"
FIRST_SEED = 1000
EPISODE_COUNT = 1050
EPISODE_STEPS = 200
SETTLING_WINDOW = 100  # final steps used for the residual angle, 5 s at dt = 0.05
INTEGRAL_GAIN_ATTRIBUTE = "ki"
SUCCESS_THRESHOLD = -150.0  # fast swing-up criterion of Section 5.5.2


def load_policy_class(policy_path: Path) -> type:
    """Import the policy module and return the single class it defines."""
    spec = importlib.util.spec_from_file_location("discovered_policy", policy_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import a policy from {policy_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    classes = [
        obj for obj in vars(module).values()
        if isinstance(obj, type) and obj.__module__ == module.__name__
    ]
    if len(classes) != 1:
        raise ValueError(f"expected exactly one class in {policy_path}, found {len(classes)}")
    return classes[0]


def angle_of(observation: np.ndarray) -> float:
    """Recover theta from the (cos theta, sin theta, theta_dot) observation."""
    return float(np.arctan2(observation[1], observation[0]))


def run_episode(env, policy_class: type, seed: int, disable_integral: bool) -> dict:
    """Run one episode with a fresh policy instance and return its measurements."""
    policy = policy_class(3, 1)
    if disable_integral:
        if not hasattr(policy, INTEGRAL_GAIN_ATTRIBUTE):
            raise AttributeError(f"the policy has no '{INTEGRAL_GAIN_ATTRIBUTE}' attribute to ablate")
        setattr(policy, INTEGRAL_GAIN_ATTRIBUTE, 0.0)

    low, high = env.action_space.low, env.action_space.high
    observation, _ = env.reset(seed=seed)
    initial_angle = angle_of(observation)

    episode_return = 0.0
    angles = []
    for _ in range(EPISODE_STEPS):
        action = np.clip(np.asarray(policy(observation), dtype=float).reshape(-1), low, high)
        observation, reward, terminated, truncated, _ = env.step(action)
        episode_return += float(reward)
        angles.append(angle_of(observation))
        if terminated or truncated:
            break

    settled = np.abs(np.degrees(np.array(angles[-SETTLING_WINDOW:])))
    return {
        "initial_angle_rad": initial_angle,
        "return": episode_return,
        "residual_angle_deg": float(settled.mean()),
    }


def summarise(records: list[dict]) -> dict:
    """Aggregate the paired records into the figures quoted in Section 5.8.1."""
    baseline_returns = np.array([r["return_with_integral"] for r in records])
    ablated_returns = np.array([r["return_without_integral"] for r in records])
    baseline_angles = np.array([r["residual_angle_deg_with_integral"] for r in records])
    ablated_angles = np.array([r["residual_angle_deg_without_integral"] for r in records])

    return {
        "episodes": len(records),
        "seed_range": [FIRST_SEED, FIRST_SEED + len(records) - 1],
        "return_median_with_integral": float(np.median(baseline_returns)),
        "return_median_without_integral": float(np.median(ablated_returns)),
        "return_mean_with_integral": float(baseline_returns.mean()),
        "return_mean_without_integral": float(ablated_returns.mean()),
        "return_max_absolute_change": float(np.abs(ablated_returns - baseline_returns).max()),
        "fast_swingups_with_integral": int((baseline_returns > SUCCESS_THRESHOLD).sum()),
        "fast_swingups_without_integral": int((ablated_returns > SUCCESS_THRESHOLD).sum()),
        "residual_angle_deg_with_integral": float(baseline_angles.mean()),
        "residual_angle_deg_without_integral": float(ablated_angles.mean()),
        "residual_angle_reduction_percent": float(100 * (1 - ablated_angles.mean() / baseline_angles.mean())),
        "episodes_with_smaller_residual_angle": int((ablated_angles < baseline_angles).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    policy_class = load_policy_class(args.policy)
    env = gym.make(ENV_ID)

    records = []
    for seed in range(FIRST_SEED, FIRST_SEED + EPISODE_COUNT):
        baseline = run_episode(env, policy_class, seed, disable_integral=False)
        ablated = run_episode(env, policy_class, seed, disable_integral=True)
        records.append({
            "seed": seed,
            "initial_angle_rad": baseline["initial_angle_rad"],
            "return_with_integral": baseline["return"],
            "return_without_integral": ablated["return"],
            "residual_angle_deg_with_integral": baseline["residual_angle_deg"],
            "residual_angle_deg_without_integral": ablated["residual_angle_deg"],
        })
    env.close()

    summary = summarise(records)
    document = {
        "study": "Paired ablation of the integral action, Pendulum-v1",
        "thesis_reference": "Section 5.8.1",
        "environment": ENV_ID,
        "episode_steps": EPISODE_STEPS,
        "settling_window_steps": SETTLING_WINDOW,
        "fast_swingup_threshold": SUCCESS_THRESHOLD,
        "policy": str(args.policy.relative_to(REPO_ROOT)) if args.policy.is_relative_to(REPO_ROOT) else args.policy.name,
        "library_versions": {"gymnasium": gym.__version__, "numpy": np.__version__},
        "summary": summary,
        "episodes_detail": records,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        json.dump(document, handle, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
