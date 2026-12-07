#!/usr/bin/env python3
"""Score of the heuristic controller of the authors' moon-lander template, with and without the no-op step.

Why: the paper states two things about this controller, which the LunarLander-v3 template of the
campaign leaves out:
  - Section 6.1: alone, it scores a median of 266.4 under the protocol of the comparison;
  - Section 6.7: it scores 266.42 with the single no-op step that the MLES-side evaluator takes
    before the policy acts, and 263.33 without that step.
Those values were measured outside the cluster, under Gymnasium 1.4.0. The campaign ran under
Gymnasium 1.3.0. This script measures them in the environment of the campaign.

What it does (LunarLander-v3, the 21 evaluation seeds 42 to 62, median of the 21 returns):
  1. takes the controller from the authors' file llm4ad/task/machine_learning/moon_lander/template.py;
  2. scores it with the evaluator of the campaign, unchanged (with the no-op step);
  3. scores it with a copy of the same episode loop, with and without the no-op step;
  4. checks that the copy with the step gives exactly the returns of the campaign evaluator;
  5. prints the library versions and compares the medians with the values in the paper.

It writes one file, logs/campaign/analysis/heuristic_noop_check_<date>_<time>.json, and nothing else.
No model is called and no GPU is used.

Usage (from the MLES folder, inside the environment of the campaign):
  python example/mles_ecpg/heuristic_noop_check.py
"""

import copy
import json
import os
import platform
import random
import sys
import time

import gymnasium as gym
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from llm4ad.task.machine_learning.lunar_lander_ecpg.evaluation import (  # noqa: E402
    ENV_ID,
    EVALUATION_SEEDS,
    VALID_ACTIONS,
    LunarLanderECPGEvaluation,
)
from llm4ad.task.machine_learning.moon_lander.template import template_program  # noqa: E402

IN_PAPER = {"with the no-op step": 266.42, "without the no-op step": 263.33}
MAX_STEPS = 1000


def heuristic():
    """The function choose_action exactly as the authors' template defines it."""
    space = {}
    exec(template_program, space)
    return space["choose_action"]


def episode(policy, seed: int, noop: bool) -> float:
    """One episode with the loop of the campaign evaluator; noop=False leaves out the first step."""
    np_state, py_state = np.random.get_state(), random.getstate()
    np.random.seed(seed); random.seed(seed)
    env = gym.make(ENV_ID)
    try:
        observation, _ = env.reset(seed=seed)
        action = 0
        total = 0.0
        pre_observation = copy.deepcopy(observation)
        if noop:
            observation, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
        for i in range(1, MAX_STEPS + 1):
            action = int(policy(observation, action, pre_observation))
            if action not in VALID_ACTIONS:
                raise ValueError(f"invalid action {action!r}")
            pre_observation = copy.deepcopy(observation)
            observation, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            if terminated or truncated or i == MAX_STEPS:
                break
        return total
    finally:
        np.random.set_state(np_state); random.setstate(py_state)
        env.close()


def describe(returns) -> dict:
    return {
        "median": float(np.median(returns)),
        "mean": float(np.mean(returns)),
        "min": float(np.min(returns)),
        "max": float(np.max(returns)),
        "at_200_or_more": int(sum(r >= 200 for r in returns)),
        "returns": [float(r) for r in returns],
    }


def versions() -> dict:
    out = {"python": platform.python_version(), "gymnasium": gym.__version__, "numpy": np.__version__}
    try:
        import Box2D
        out["Box2D"] = getattr(Box2D, "__version__", "unknown")
    except Exception as error:                        # the physics library has no version to read
        out["Box2D"] = f"not read ({type(error).__name__})"
    return out


def main() -> int:
    policy = heuristic()
    seeds = list(EVALUATION_SEEDS)
    found = versions()
    print("HEURISTIC CONTROLLER OF THE AUTHORS' MOON-LANDER TEMPLATE, WITH AND WITHOUT THE NO-OP STEP")
    print(f"Machine {platform.node()}; " + ", ".join(f"{k} {v}" for k, v in found.items()))
    print(f"Environment {ENV_ID}; seeds {seeds[0]} to {seeds[-1]} ({len(seeds)} episodes); score = median return")
    print()

    evaluator = LunarLanderECPGEvaluation(whocall="check", render_evidence=False)
    campaign = []
    for seed in seeds:
        result = evaluator.evaluate_single(policy, seed)
        if isinstance(result, dict) or result is None:
            print(f"The campaign evaluator failed on seed {seed}: {result}")
            return 1
        campaign.append(result[0]["episode_return"])
    with_step = [episode(policy, seed, noop=True) for seed in seeds]
    without_step = [episode(policy, seed, noop=False) for seed in seeds]

    rows = {
        "campaign evaluator (has the no-op step)": describe(campaign),
        "copy of its loop, with the no-op step": describe(with_step),
        "copy of its loop, without the no-op step": describe(without_step),
    }
    print(f"{'':44}{'median':>9}{'mean':>9}{'min':>9}{'max':>9}  episodes at 200 or more")
    for label, d in rows.items():
        print(f"{label:44}{d['median']:>9.2f}{d['mean']:>9.2f}{d['min']:>9.2f}{d['max']:>9.2f}  {d['at_200_or_more']} of {len(seeds)}")
    print()

    same_loop = campaign == with_step
    print("Check 1. The copy with the step gives exactly the returns of the campaign evaluator: "
          + ("YES" if same_loop else "NO (the comparison below is then not reliable)"))
    measured = {"with the no-op step": rows["campaign evaluator (has the no-op step)"]["median"],
                "without the no-op step": rows["copy of its loop, without the no-op step"]["median"]}
    agree = True
    print("Check 2. Medians against the values in the paper (two decimals):")
    for label, value in IN_PAPER.items():
        same = round(measured[label], 2) == value
        agree = agree and same
        print(f"    {label:24} in the paper {value:.2f}   measured here {measured[label]:.2f}   {'same' if same else 'DIFFERENT'}")
    print(f"    Section 6.1 gives the first value with one decimal (266.4): measured here {measured['with the no-op step']:.1f}")
    print(f"    Difference between the two medians: {measured['with the no-op step'] - measured['without the no-op step']:+.2f}")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    folder = os.path.join(ROOT, "logs", "campaign", "analysis")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"heuristic_noop_check_{stamp}.json")
    with open(path, "w") as handle:
        json.dump({"written": stamp, "machine": platform.node(), "versions": found, "environment": ENV_ID,
                   "seeds": seeds, "in_paper": IN_PAPER, "copy_equals_campaign_evaluator": same_loop,
                   "medians_equal_paper": agree, "results": rows}, handle, indent=1)
    print()
    print(f"Written: {path}")
    print("HEURISTIC CHECK COMPLETE: " + ("the values in the paper are confirmed in this environment."
                                          if same_loop and agree else "the values differ; see above."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
