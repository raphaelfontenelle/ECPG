#!/usr/bin/env python3
"""The ECPG policies of the comparison under the seeding rule and the action rule of the MLES-side evaluators.

Why: besides the no-op step, the evaluators of the two sides differ in two rules.

  seeding   the MLES-side evaluators seed numpy's and Python's generators with the episode seed before
            every episode; the ECPG executor seeds nothing during a block (the comparison seeded the
            generators with 42 once, before the policy instance was built);
  actions   the MLES-side LunarLander-v3 evaluator fails a program that returns an action outside 0..3 and
            the Pendulum-v1 one fails on a torque that is not finite; the ECPG executor clips the action.

None of the best MLES programs draws random numbers or returned an invalid action (stats/noop_step.md),
so neither rule can change an MLES score. This script measures the two rules on the other side: the best
policy of each of the 60 published ECPG prop runs (30 per environment), on both seed blocks.

  as_compared    the loop of the comparison (a copy of run_block of
                 overlay/example/mles_ecpg/ecpg_heldout_eval.py). Counted in this pass: the actions outside
                 the valid range before the clip, and the torques that are not finite.
  per_episode    the same loop with the generators also seeded with the episode seed before every episode.
  other seeds    for the policies that mention `random`: the same loop with the generators seeded once with
                 0 to 9 in place of 42 (ten draws of the block).

The two rules are compared on returns computed in the same run of this script, so the comparison does not
depend on the machine.

Check against the stored returns (made on the cluster with gymnasium 1.3.0, numpy 1.26.4 and Box2D 2.3.10):
on LunarLander-v3 the as_compared returns must equal them, and the script stops with exit code 1 when they
do not. On Pendulum-v1 another machine was seen to reproduce the stored returns only approximately with the
same library versions (in the last digits for most policies, by more for the policies that never settle);
the differences are written to the file and printed, and they do not stop the script.

It reads only results/ and writes one JSON file. No model is called and no GPU is used.

  python3 evaluator_checks/seeding_check.py --out checks/seeding_check_<date>.json
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = ("LunarLander-v3", "Pendulum-v1")
BLOCKS = {"evaluation": 42, "heldout": 100}   # first seed of each block; episode e uses first seed + e
EPISODES = 21
MAX_STEPS = 1000
COMPARISON_SEED = 42
OTHER_SEEDS = tuple(range(10))
TOLERANCE = 1e-9
EXACT = ("LunarLander-v3",)   # environments whose stored returns were reproduced to the last digit on another machine
RANDOM = re.compile(r"\brandom\b")


def block(env_name: str, code: str, first_seed: int, initial_seed: int, per_episode: bool) -> dict:
    """21 episodes with one policy instance. Returns the returns and the counts of out-of-range actions."""
    out = {"returns": [], "steps": 0, "outside_range": 0, "not_finite": 0, "problem": None}
    env = gym.make(env_name)
    np_state, py_state = np.random.get_state(), random.getstate()
    try:
        discrete = hasattr(env.action_space, "n")
        obs_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n if discrete else env.action_space.shape[0]
        namespace = {"__name__": "ecpg_policy"}
        exec(compile(code.strip(), "<ecpg policy>", "exec"), namespace)
        np.random.seed(initial_seed)
        random.seed(initial_seed)
        policy = namespace["Policy"](obs_dim, action_dim)
        for episode in range(EPISODES):
            seed = first_seed + episode
            if per_episode:
                np.random.seed(seed)
                random.seed(seed)
            state, _ = env.reset(seed=seed)
            total, steps, done = 0, 0, False
            while not done and steps < MAX_STEPS:
                action = policy(state)
                if discrete:
                    action = int(action) if not isinstance(action, (int, np.integer)) else action
                    if action < 0 or action > env.action_space.n - 1:
                        out["outside_range"] += 1
                    action = max(0, min(action, env.action_space.n - 1))
                else:
                    if not isinstance(action, np.ndarray):
                        action = np.array([action])
                    raw = np.asarray(action, dtype=float).reshape(-1)
                    if not np.all(np.isfinite(raw)):
                        out["not_finite"] += 1
                    elif np.any(raw < env.action_space.low) or np.any(raw > env.action_space.high):
                        out["outside_range"] += 1
                    action = np.clip(action, env.action_space.low, env.action_space.high)
                state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                total += reward
                steps += 1
            out["returns"].append(float(total))
            out["steps"] += steps
    except Exception as exc:
        out["problem"] = f"{type(exc).__name__}: {exc}"[:200]
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)
        env.close()
    return out


def run(job: tuple) -> tuple:
    key, env_name, code, first_seed, initial_seed, per_episode = job
    return key, block(env_name, code, first_seed, initial_seed, per_episode)


def newest(folder: Path, pattern: str) -> tuple:
    found = sorted(folder.glob(pattern))
    if not found:
        raise SystemExit(f"no file {pattern} under {folder}")
    return found[-1].name, json.loads(found[-1].read_text())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", default=str(ROOT / "results"), help="the results folder of the pack")
    parser.add_argument("--out", required=True, help="JSON file to write")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    source_name, source = newest(Path(args.results) / "analysis", "ecpg_heldout_*.json")
    runs = [r for r in source["runs"] if r["env"] in ENVIRONMENTS]
    jobs = []
    for r in runs:
        for name, first in BLOCKS.items():
            jobs.append(((r["env"], r["run"], name, "as_compared"), r["env"], r["policy_code"], first, COMPARISON_SEED, False))
            jobs.append(((r["env"], r["run"], name, "per_episode"), r["env"], r["policy_code"], first, COMPARISON_SEED, True))
            if RANDOM.search(r["policy_code"]):
                for seed in OTHER_SEEDS:
                    jobs.append(((r["env"], r["run"], name, f"seed_{seed}"), r["env"], r["policy_code"], first, seed, False))
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        scored = dict(pool.map(run, jobs, chunksize=4))

    problems, worst, policies = [], {name: 0.0 for name in ENVIRONMENTS}, []
    for r in runs:
        mentions = bool(RANDOM.search(r["policy_code"]))
        if mentions != bool(r["uses_random"]):
            problems.append(f"{r['env']} run {r['run']}: the flag uses_random of {source_name} is {r['uses_random']}")
        entry = {"environment": r["env"], "run": r["run"], "folder": r["folder"], "published": r["published"],
                 "mentions_random": mentions,
                 "lines_with_random": [line.strip()[:160] for line in r["policy_code"].splitlines() if RANDOM.search(line)]}
        for name, reference in (("evaluation", r["evaluation_block"]["returns"]), ("heldout", r["heldout"]["returns"])):
            cell = {}
            for mode in ["as_compared", "per_episode"] + ([f"seed_{s}" for s in OTHER_SEEDS] if mentions else []):
                got = scored[(r["env"], r["run"], name, mode)]
                if got["problem"]:
                    problems.append(f"{r['env']} run {r['run']} {name} {mode}: {got['problem']}")
                    continue
                if mode == "as_compared":
                    cell[mode] = {k: got[k] for k in ("returns", "steps", "outside_range", "not_finite")}
                    cell["largest_difference_from_stored"] = max(abs(a - b) for a, b in zip(got["returns"], reference))
                    cell["difference_of_the_median_from_stored"] = abs(float(np.median(got["returns"])) - float(np.median(reference)))
                    worst[r["env"]] = max(worst[r["env"]], cell["largest_difference_from_stored"])
                elif mode == "per_episode":
                    cell[mode] = {"returns": got["returns"]}
                else:
                    cell.setdefault("other_seeds", {})[mode[5:]] = got["returns"]
            entry[name] = cell
        policies.append(entry)

    for name in EXACT:
        if worst[name] > TOLERANCE:
            problems.append(f"{name}: largest difference between the as_compared returns and the stored returns: {worst[name]}")
    doc = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script": "evaluator_checks/seeding_check.py",
        "source": f"results/analysis/{source_name}",
        "versions": {"python": platform.python_version(), "gymnasium": gym.__version__, "numpy": np.__version__,
                     "Box2D": __import__("Box2D").__version__},
        "machine": platform.machine(),
        "versions_of_the_stored_returns": {"gymnasium": source.get("gymnasium"), "numpy": source.get("numpy")},
        "blocks": {name: [first, first + EPISODES - 1] for name, first in BLOCKS.items()},
        "comparison_seed": COMPARISON_SEED,
        "other_seeds": list(OTHER_SEEDS),
        "seconds": round(time.time() - started, 1),
        "largest_difference_from_stored": worst,
        "stored_returns_must_be_equal_for": list(EXACT),
        "problems": problems,
        "policies": policies,
    }
    Path(args.out).write_text(json.dumps(doc, indent=1) + "\n")

    for env_name in ENVIRONMENTS:
        group = [p for p in policies if p["environment"] == env_name]
        flagged = [p for p in group if p["mentions_random"]]
        moved = [p for p in group if any(a != b for name in BLOCKS
                                         for a, b in zip(p[name]["as_compared"]["returns"], p[name]["per_episode"]["returns"]))]
        outside = [p for p in group if any(p[name]["as_compared"]["outside_range"] for name in BLOCKS)]
        not_finite = [p for p in group if any(p[name]["as_compared"]["not_finite"] for name in BLOCKS)]
        print(f"{env_name}: {len(group)} policies, {len(flagged)} mention random, {len(moved)} change a return when the "
              f"generators are seeded before every episode, {len(outside)} returned an action outside the range, "
              f"{len(not_finite)} a value that is not finite; largest difference from the stored returns: {worst[env_name]:.3g}")
    print(f"written: {args.out}  ({doc['seconds']} s)")
    if problems:
        print("PROBLEMS:")
        for line in problems:
            print("  " + line)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
