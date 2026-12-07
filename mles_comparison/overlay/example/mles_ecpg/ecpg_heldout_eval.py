#!/usr/bin/env python3
"""Held-out check of the ECPG side: re-evaluate the best policy of each of the 30 thesis runs (config prop).

For LunarLander-v3 (ablation regime) and Pendulum-v1 (extended regime) it
  1. reads checkpoints/experiment_state.json of every candidate run folder under the ECPG outputs
     directory and keeps, for each of the 30 published runs, the folder whose stored
     best_reward_ever EQUALS the published value (results_30runs.json, configuration prop);
  2. takes the best policy of that run from the checkpoint itself (field best_policy_ever);
  3. re-evaluates it with the protocol of the thesis executor (one Policy(obs_dim, action_dim)
     instance for the 21 episodes, discrete actions clamped, continuous actions clipped, episode
     until terminated or truncated) on
       - the 21 evaluation seeds (42+e), whose median must reproduce the stored best_reward_ever, and
       - the 21 held-out seeds (100+e), which the search never saw;
  4. counts the prompt files of each run by type (how many code versions the run generated) and
     shows, for one refinement prompt per environment, the behaviour text the code model received;
  5. prints one line per run and writes every number to a JSON file.

NumPy and Python random generators are seeded with 42 immediately before each policy is
instantiated (the convention of the seeded Appendix B extraction); the thesis executor did not
seed them, so a policy that draws random numbers may not reproduce its stored score.

It only reads the ECPG folders. No LLM and no GPU are used.

  python3 example/mles_ecpg/ecpg_heldout_eval.py
  python3 example/mles_ecpg/ecpg_heldout_eval.py --only Pendulum-v1
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import gymnasium as gym

REPO_ROOT = Path(__file__).resolve().parents[2]
EPISODES = 21
MAX_STEPS = 1000  # as in the thesis executor
MATCH_TOLERANCE = 1e-6

# best_reward_ever of the 30 runs, configuration prop, in run order (results_30runs.json).
PUBLISHED = {
    "LunarLander-v3": [
        -128.22755505554898, -43.53757943586257, -94.05137920959498, -75.24251477211132, -11.48104172866583,
        211.70045124752176, 17.43410380136882, 252.9085025689235, -104.47619138849788, 16.235090012879468,
        161.5128992671854, -28.535505316086557, -98.72003157557059, 211.94607623505567, 196.41943202832852,
        -109.31666518284794, -66.85117516300373, -81.79477088954678, 240.1765097938528, 249.46844807528495,
        244.46226497267875, -17.01208955204983, 34.17667854818424, 237.7887913281347, 232.52737892648824,
        -34.15636155181333, 82.05153079016817, -115.23343272289836, 223.23497373405053, -11.445780940651659],
    "Pendulum-v1": [
        -124.78381361200776, -123.18470867705985, -124.81974007981599, -666.157035933465, -128.4809773138842,
        -122.83786637725417, -122.6413789799549, -126.51874829632555, -123.31785638460137, -122.93177680497433,
        -675.3652816860229, -127.69988841626986, -122.78655302871744, -123.94335535550866, -126.27907244861336,
        -268.49350029756386, -125.14699535587991, -124.8721857951152, -637.4535260297037, -227.8263189734429,
        -122.65058029180858, -125.67056738423678, -801.6710045028749, -131.88134071730184, -122.78115472172375,
        -123.83081992278757, -126.3190161703332, -126.06976880397396, -125.36482698994762, -723.8615409220279],
}
ENVIRONMENTS = {
    "LunarLander-v3": {"folder": re.compile(r"^LunarLander-v3_prop_(?P<stamp>\d{8}_\d{6})$"), "last_generation": 19,
                       "success": lambda r: r >= 200, "label": ">= 200"},
    "Pendulum-v1": {"folder": re.compile(r"^Pendulum-v1_prop_30gen_run(?P<run>\d+)_(?P<stamp>\d{8}_\d{6})$"),
                    "last_generation": 29, "success": lambda r: r > -150, "label": "> -150"},
}
GENERATING = ("initial_policy", "variation", "aggressive_variation", "improve_policy")
PROMPT_NAME = re.compile(r"^\d{8}_\d{6}_(?:\d+_)?(?:gen\d+_pop\d+_(?:iter\d+_)?)?(?P<type>.+)_prompt\.txt$")


def read_state(folder: Path):
    path = folder / "checkpoints" / "experiment_state.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def candidates(root: Path, env: str) -> list:
    found = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        m = ENVIRONMENTS[env]["folder"].match(folder.name)
        if not m:
            continue
        state = read_state(folder) or {}
        best = state.get("best_reward_ever")
        found.append({"dir": folder, "stamp": m.group("stamp"),
                      "run": int(m.group("run")) if "run" in m.groupdict() else None,
                      "generation": state.get("generation"),
                      "best": float(best) if isinstance(best, (int, float)) else None,
                      "code": state.get("best_policy_ever") or "", "info": state.get("best_policy_info"),
                      "has_state": bool(state)})
    return found


def select(env: str, folders: list, published: list) -> tuple:
    """One folder per published run: the one whose stored best_reward_ever equals the published value."""
    last = ENVIRONMENTS[env]["last_generation"]
    chosen, notes, used = [], [], set()
    for k, value in enumerate(published, start=1):
        pool = [f for f in folders if f["dir"] not in used and (f["run"] is None or f["run"] == k)]
        hits = [f for f in pool if f["best"] is not None and abs(f["best"] - value) <= MATCH_TOLERANCE]
        if not hits:
            seen = ", ".join(f"{f['dir'].name}: {f['best']}" for f in pool if f["run"] == k)
            notes.append(f"{env} run {k}: no folder stores the published value {value:.2f}" + (f" (found {seen})" if seen else ""))
            chosen.append(None)
            continue
        hits.sort(key=lambda f: (f["generation"] != last, f["stamp"]))
        if len(hits) > 1:
            notes.append(f"{env} run {k}: {len(hits)} folders store the published value {value:.2f}; using "
                         f"{hits[0]['dir'].name} (others: {', '.join(f['dir'].name for f in hits[1:])})")
        pick = hits[0]
        if pick["generation"] != last:
            notes.append(f"{env} run {k}: {pick['dir'].name} stops at generation {pick['generation']}, not {last}")
        used.add(pick["dir"])
        chosen.append(pick)
    unused = [f for f in folders if f["dir"] not in used]
    return chosen, notes, unused


def run_block(env_name: str, code: str, base_seed: int) -> list:
    """21 episodes with ONE policy instance, as the thesis executor does."""
    env = gym.make(env_name)
    try:
        discrete = hasattr(env.action_space, "n")
        obs_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n if discrete else env.action_space.shape[0]
        namespace = {"__name__": "ecpg_policy"}
        exec(compile(code.strip(), "<ecpg policy>", "exec"), namespace)
        np.random.seed(42)
        random.seed(42)
        policy = namespace["Policy"](obs_dim, action_dim)
        returns = []
        for episode in range(EPISODES):
            state, _ = env.reset(seed=base_seed + episode)
            total, steps, done = 0, 0, False
            while not done and steps < MAX_STEPS:
                action = policy(state)
                if discrete:
                    action = int(action) if not isinstance(action, (int, np.integer)) else action
                    action = max(0, min(action, env.action_space.n - 1))
                else:
                    if not isinstance(action, np.ndarray):
                        action = np.array([action])
                    action = np.clip(action, env.action_space.low, env.action_space.high)
                state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                total += reward
                steps += 1
            returns.append(float(total))
        return returns
    finally:
        env.close()


def block_stats(returns: list, success) -> dict:
    a = np.asarray(returns, dtype=float)
    return {"median": float(np.median(a)), "mean": float(a.mean()), "sd": float(a.std(ddof=1)), "min": float(a.min()),
            "p10": float(np.percentile(a, 10)), "p25": float(np.percentile(a, 25)),
            "success": int(sum(bool(success(r)) for r in a)), "returns": [float(x) for x in a]}


def prompt_counts(folder: Path) -> dict:
    counts = {}
    base = folder / "prompts"
    if base.is_dir():
        for _, _, files in os.walk(base):
            for name in files:
                if name.endswith("_prompt.txt"):
                    m = PROMPT_NAME.match(name)
                    kind = m.group("type") if m else "unrecognised name"
                    counts[kind] = counts.get(kind, 0) + 1
    return counts


BEHAVIOUR_MARKERS = ("YOUR CURRENT CONTROLLER BEHAVIOR", "VISUAL ANALYSIS:", "VIDEO ANALYSIS:")


def behaviour_sample(folder: Path, chars: int = 700) -> str:
    """The text that follows the behaviour marker in the first refinement prompt of a run."""
    base = folder / "prompts"
    names = sorted(str(p) for p in base.rglob("*improve_policy_prompt.txt")) if base.is_dir() else []
    if not names:
        return "(no refinement prompt in this folder)"
    text = Path(names[0]).read_text(errors="ignore")
    for marker in BEHAVIOUR_MARKERS:
        at = text.find(marker)
        if at >= 0:
            return f"[{Path(names[0]).name}] " + " ".join(text[at:at + chars].split())
    return f"[{Path(names[0]).name}] (no behaviour marker in this prompt)"


def fmt(value, width=9, digits=2) -> str:
    return f"{value:>{width}.{digits}f}" if isinstance(value, (int, float)) else f"{'-':>{width}}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=os.environ.get("ECPG_OUTPUTS", "outputs"),
                        help="directory with the ECPG run folders (default: $ECPG_OUTPUTS, else ./outputs)")
    parser.add_argument("--only", default=None, choices=sorted(ENVIRONMENTS), help="one environment only")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "logs" / "campaign" / "analysis"))
    parser.add_argument("--published", default=None, help="JSON file {environment: [30 values]} replacing the thesis values (tests)")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        sys.exit(f"ECPG outputs directory not found: {root}")
    published = json.loads(Path(args.published).read_text()) if args.published else PUBLISHED

    print(f"ECPG runs: {root}")
    print(f"gymnasium {gym.__version__}, numpy {np.__version__}, python {sys.version.split()[0]}")
    print("A run is the folder whose stored best_reward_ever equals the published value (results_30runs.json, prop).")
    results, problems, summary = [], [], []
    for env in sorted(published):
        if args.only and env != args.only:
            continue
        spec = ENVIRONMENTS[env]
        folders = candidates(root, env)
        chosen, notes, unused = select(env, folders, published[env])
        problems.extend(notes)
        print(f"\n{env}: {len(folders)} candidate folders, {sum(c is not None for c in chosen)} of {len(published[env])} published runs found")
        print(f"{'run':>4}{'published':>11}{'gen':>5}  {'reproduced':<11}{'median 42+e':>12}{'held 100+e':>11}{'mean':>9}{'min':>9}"
              f"{'ok42':>6}{'ok100':>6}{'rnd':>5}{'versions':>9}{'fixes':>6}  folder")
        totals = {}
        for k, pick in enumerate(chosen, start=1):
            entry = {"env": env, "run": k, "published": published[env][k - 1], "folder": pick["dir"].name if pick else None}
            if pick is None:
                print(f"{k:>4}{published[env][k - 1]:>11.2f}  no folder found", flush=True)
                results.append(entry)
                continue
            counts = prompt_counts(pick["dir"])
            for kind, n in counts.items():
                totals[kind] = totals.get(kind, 0) + n
            versions = sum(counts.get(kind, 0) for kind in GENERATING)
            fixes = sum(n for kind, n in counts.items() if kind.startswith("fix"))
            uses_random = bool(re.search(r"\brandom\b", pick["code"]))
            entry.update({"generation": pick["generation"], "stored_best": pick["best"], "best_policy_info": pick["info"],
                          "uses_random": uses_random, "prompt_counts": counts, "versions_generated": versions,
                          "policy_code": pick["code"]})
            repro, eval_stats, held_stats = "-", None, None
            if not pick["code"].strip():
                repro = "no code"
                problems.append(f"{env} run {k}: the checkpoint has no best_policy_ever")
            else:
                block = "evaluation seeds"
                try:
                    with contextlib.redirect_stdout(io.StringIO()):  # generated policies may print
                        eval_returns = run_block(env, pick["code"], 42)
                    eval_stats = block_stats(eval_returns, spec["success"])
                    gap = abs(eval_stats["median"] - pick["best"])
                    repro = "exact" if gap <= MATCH_TOLERANCE else f"off {gap:.3g}"
                    entry["reproduction_gap"] = gap
                    if gap > MATCH_TOLERANCE:
                        problems.append(f"{env} run {k}: rerun median on 42+e is {eval_stats['median']:.2f}, stored "
                                        f"{pick['best']:.2f}" + (" (the policy draws random numbers)" if uses_random else ""))
                    block = "held-out seeds"
                    with contextlib.redirect_stdout(io.StringIO()):
                        held_returns = run_block(env, pick["code"], 100)
                    held_stats = block_stats(held_returns, spec["success"])
                except Exception as exc:  # a policy that cannot run here is reported, not hidden
                    if eval_stats is None:
                        repro = "ERROR"
                    problems.append(f"{env} run {k}: {block}: {type(exc).__name__}: {str(exc)[:160]}")
            entry.update({"evaluation_block": eval_stats, "heldout": held_stats})
            print(f"{k:>4}{published[env][k - 1]:>11.2f}{str(pick['generation']):>5}  {repro:<11}"
                  f"{fmt(eval_stats and eval_stats['median'], 12)}{fmt(held_stats and held_stats['median'], 11)}"
                  f"{fmt(held_stats and held_stats['mean'])}{fmt(held_stats and held_stats['min'])}"
                  f"{str(eval_stats['success'] if eval_stats else '-'):>6}{str(held_stats['success'] if held_stats else '-'):>6}"
                  f"{('yes' if uses_random else 'no'):>5}{versions:>9}{fixes:>6}  {pick['dir'].name}", flush=True)
            results.append(entry)

        rows = [r for r in results if r["env"] == env and r.get("heldout")]
        line = f"  {env}: {len(rows)} runs evaluated"
        if rows:
            pub = [r["published"] for r in rows]
            ev = [r["evaluation_block"]["median"] for r in rows]
            he = [r["heldout"]["median"] for r in rows]
            ok = spec["success"]
            line += (f" | published best: mean {np.mean(pub):.2f}, median {np.median(pub):.2f}"
                     f" | rerun 42+e: mean {np.mean(ev):.2f}, at success level {sum(bool(ok(v)) for v in ev)}/{len(ev)}"
                     f" | held-out 100+e: mean {np.mean(he):.2f}, median {np.median(he):.2f}, at success level "
                     f"{sum(bool(ok(v)) for v in he)}/{len(he)}"
                     f" | episodes solved {sum(r['evaluation_block']['success'] for r in rows)}/{EPISODES * len(rows)} -> "
                     f"{sum(r['heldout']['success'] for r in rows)}/{EPISODES * len(rows)}")
        summary.append(line)
        counted = [r for r in results if r["env"] == env and r.get("prompt_counts") is not None]
        if counted:
            versions = [r["versions_generated"] for r in counted]
            calls = [sum(r["prompt_counts"].values()) for r in counted]
            summary.append(f"    prompt files per run: code versions generated {min(versions)}-{max(versions)} "
                           f"(mean {np.mean(versions):.0f}); all prompt files {min(calls)}-{max(calls)} (mean {np.mean(calls):.0f})")
            summary.append("    prompt files by type, all runs: " + ", ".join(f"{k} {v}" for k, v in sorted(totals.items())))
        first = next((c for c in chosen if c is not None), None)
        if first is not None:
            summary.append("    behaviour text in one refinement prompt: " + behaviour_sample(first["dir"]))
        if unused:
            summary.append(f"    folders not used ({len(unused)}): " + "; ".join(
                f"{f['dir'].name} gen {f['generation']} best {fmt(f['best'], 0).strip()}" for f in unused))

    print("\nSummary:")
    for line in summary:
        print(line)
    print("Per-episode success: " + "; ".join(f"{env} {spec['label']}" for env, spec in ENVIRONMENTS.items())
          + "  (ok42 / ok100 = successful episodes out of 21; rnd = the policy code mentions random;"
          + f" versions = prompt files of types {', '.join(GENERATING)})")
    if problems:
        print("\nCHECK THESE:")
        for line in problems:
            print("  - " + line)
    else:
        print("\nNo problem found.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"ecpg_heldout_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out_path.write_text(json.dumps({"root": str(root), "gymnasium": gym.__version__, "numpy": np.__version__,
                                    "runs": results, "problems": problems}, indent=1))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
