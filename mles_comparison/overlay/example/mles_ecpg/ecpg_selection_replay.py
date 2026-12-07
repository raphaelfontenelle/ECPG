#!/usr/bin/env python3
"""Replay the run-selection rule of the thesis tables and report what it kept and what it left out.

The thesis numbers come from extract_all_data_30runs.py, which, for each environment and
configuration,
  - lists outputs/<env>_<config>_*/checkpoints/experiment_state.json            (ablation regime)
    or    outputs/<env>_<config>_30gen_run*_*/checkpoints/experiment_state.json (extended regime),
  - sorts the paths alphabetically (folder names end with the start time of the run),
  - keeps a run when its checkpoint is at the last generation or beyond AND best_reward_ever is finite,
  - takes the first 30 kept runs.

This script applies exactly that rule to the folders as they are today and prints, per group, how
many runs it kept, how many it skipped before the 30th (and why), how many valid runs exist beyond
the 30th, whether the mean of the 30 equals the published mean, and the mean over all valid runs.
For the runs skipped because their best score is not finite it prints what the checkpoint and the
prompt folder contain. It also writes the list of the 30 folders of every group (the manifest of
the thesis tables).

It only reads the ECPG folders. Standard library only.

  python3 example/mles_ecpg/ecpg_selection_replay.py
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
N_RUNS = 30
ABLATION = {"envs": ["LunarLander-v3", "Reacher-v5"], "last_generation": 19, "suffix": "_*",
            "configs": ["BL", "BL2", "prop", "ab1", "ab2", "ab3", "ab4", "pod_rep", "metrics", "full"]}
EXTENDED = {"envs": ["Swimmer-v5", "Pendulum-v1", "HalfCheetah-v5"], "last_generation": 29,
            "suffix": "_30gen_run*_*", "configs": ["prop", "pod_rep"]}
# Means printed in results_30runs.md (generated 26 April 2026).
PUBLISHED_MEAN = {
    ("LunarLander-v3", "BL"): -204.42, ("LunarLander-v3", "BL2"): -14.04, ("LunarLander-v3", "prop"): 53.07,
    ("LunarLander-v3", "ab1"): 47.75, ("LunarLander-v3", "ab2"): 25.31, ("LunarLander-v3", "ab3"): -57.28,
    ("LunarLander-v3", "ab4"): -121.55, ("LunarLander-v3", "pod_rep"): 31.78, ("LunarLander-v3", "metrics"): 44.57,
    ("LunarLander-v3", "full"): 52.54,
    ("Reacher-v5", "BL"): -88.17, ("Reacher-v5", "BL2"): -13.33, ("Reacher-v5", "prop"): -7.67,
    ("Reacher-v5", "ab1"): -7.04, ("Reacher-v5", "ab2"): -8.97, ("Reacher-v5", "ab3"): -7.78,
    ("Reacher-v5", "ab4"): -8.71, ("Reacher-v5", "pod_rep"): -19.33, ("Reacher-v5", "metrics"): -7.62,
    ("Reacher-v5", "full"): -7.04,
    ("Swimmer-v5", "prop"): 231.02, ("Swimmer-v5", "pod_rep"): 208.22, ("Pendulum-v1", "prop"): -229.19,
    ("Pendulum-v1", "pod_rep"): -166.99, ("HalfCheetah-v5", "prop"): 1313.98, ("HalfCheetah-v5", "pod_rep"): 1004.27,
}
RUN_NUMBER = re.compile(r"_run(\d+)_")
GENERATING = ("initial_policy", "aggressive_variation", "variation", "improve_policy")   # aggressive before variation
OTHER_TYPES = ("fix_errors", "analyze_video")


def population_summary(state: dict) -> dict:
    """How many entries of all_generations carry a finite reward (layout: list of generations, each a list of entries)."""
    try:
        entries = finite = 0
        best = None
        for generation in state.get("all_generations") or []:
            for entry in generation or []:
                if entry is None:
                    continue
                entries += 1
                reward = entry.get("reward")
                if isinstance(reward, (int, float)) and math.isfinite(reward):
                    finite += 1
                    best = reward if best is None else max(best, reward)
        return {"entries": entries, "entries_with_finite_reward": finite, "best_finite_reward_in_entries": best}
    except Exception as error:                                     # layout different from the expected one
        return {"entries": None, "entries_with_finite_reward": None, "best_finite_reward_in_entries": None,
                "note": f"all_generations not read: {type(error).__name__}"}


def classify(path: str, last_generation: int) -> tuple:
    """The test of extract_all_data_30runs.py, with the reason when a run is not kept."""
    try:
        with open(path) as handle:
            state = json.load(handle)
    except Exception:
        return "unreadable", None, None
    generation = state.get("generation", -1)
    if not isinstance(generation, (int, float)) or generation < last_generation:
        return "incomplete", None, None
    best = state.get("best_reward_ever")
    if best is None or not isinstance(best, (int, float)) or not math.isfinite(best):
        detail = {"generation": generation, "best_reward_ever": repr(best),
                  "has_best_policy": bool(state.get("best_policy_ever"))}
        detail.update(population_summary(state))
        return "not finite", None, detail
    return "valid", float(best), None


def prompt_counts(run_folder: str) -> dict:
    counts = {"code": 0, "fix_errors": 0, "analyze_video": 0, "other": 0}
    for _, _, files in os.walk(os.path.join(run_folder, "prompts")):
        for name in files:
            if not name.endswith("_prompt.txt"):
                continue
            if any(name.endswith(f"_{kind}_prompt.txt") for kind in GENERATING):
                counts["code"] += 1
            else:
                kind = next((k for k in OTHER_TYPES if name.endswith(f"_{k}_prompt.txt")), "other")
                counts[kind] += 1
    return counts


def replay(outputs: str, env: str, config: str, regime: dict) -> dict:
    paths = sorted(glob.glob(f"{outputs}/{env}_{config}{regime['suffix']}/checkpoints/experiment_state.json"))
    rows = []
    for path in paths:
        status, best, detail = classify(path, regime["last_generation"])
        rows.append({"folder": path.split("/")[-3], "status": status, "best": best, "detail": detail})
    valid = [r for r in rows if r["status"] == "valid"]
    used = valid[:N_RUNS]
    cut = rows.index(used[-1]) + 1 if used else 0          # everything up to the last run that is used
    before = rows[:cut]
    extra = valid[N_RUNS:]
    not_finite = []
    for r in before:
        if r["status"] == "not finite":
            item = {"folder": r["folder"]}
            item.update(r["detail"])
            item["prompt_files"] = prompt_counts(os.path.join(outputs, r["folder"]))
            not_finite.append(item)
    group = {
        "env": env, "config": config, "state_files": len(rows), "valid": len(valid), "used": len(used),
        "skipped_before_last_used": {k: sum(r["status"] == k for r in before) for k in ("incomplete", "not finite", "unreadable")},
        "skipped_not_finite": not_finite,
        "valid_not_used": len(extra), "valid_not_used_folders": [(r["folder"], r["best"]) for r in extra],
        "mean_used": sum(r["best"] for r in used) / len(used) if used else None,
        "mean_all_valid": sum(r["best"] for r in valid) / len(valid) if valid else None,
        "used_folders": [(r["folder"], r["best"]) for r in used],
        "first_used": used[0]["folder"] if used else None, "last_used": used[-1]["folder"] if used else None,
    }
    if regime is ABLATION:
        plain = re.compile(rf"^{re.escape(env)}_{re.escape(config)}_\d{{8}}_\d{{6}}$")
        group["used_with_other_folder_name"] = [r["folder"] for r in used if not plain.match(r["folder"])]
    else:
        numbers = [m.group(1) if (m := RUN_NUMBER.search(r["folder"])) else "?" for r in used]
        group["run_numbers_used"] = numbers
        group["run_numbers_used_more_than_once"] = sorted({n for n in numbers if numbers.count(n) > 1})
    return group


def stamp_of(folder) -> str:
    return folder[-15:] if folder else "-"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", default=os.environ.get("ECPG_OUTPUTS", "outputs"),
                        help="directory with the ECPG run folders (default: $ECPG_OUTPUTS, else ./outputs)")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "logs" / "campaign" / "analysis"))
    args = parser.parse_args()
    if not os.path.isdir(args.outputs):
        sys.exit(f"ECPG outputs directory not found: {args.outputs}")

    print(f"Outputs: {args.outputs}")
    print("Rule replayed: paths sorted by name; kept when generation >= last generation and best_reward_ever is finite; first 30 kept.")
    print("skipped = state files before the 30th run used that were not kept: incomplete / best not finite / unreadable")
    print(f"{'environment':<16}{'config':<9}{'files':>6}{'valid':>6}{'used':>5}  {'skipped':<12}{'valid, unused':>14}"
          f"{'mean of the 30':>16}{'published':>11}  {'same':<5}{'mean, all valid':>16}  last run used", flush=True)
    groups, notes = [], []
    for regime in (ABLATION, EXTENDED):
        for env in regime["envs"]:
            for config in regime["configs"]:
                g = replay(args.outputs, env, config, regime)
                groups.append(g)
                published = PUBLISHED_MEAN.get((env, config))
                same = "-" if g["mean_used"] is None or published is None else ("yes" if abs(g["mean_used"] - published) < 0.006 else "NO")
                s = g["skipped_before_last_used"]
                mean_used = "-" if g["mean_used"] is None else f"{g['mean_used']:.2f}"
                mean_all = "-" if g["mean_all_valid"] is None else f"{g['mean_all_valid']:.2f}"
                print(f"{env:<16}{config:<9}{g['state_files']:>6}{g['valid']:>6}{g['used']:>5}  "
                      f"{str(s['incomplete']) + ' / ' + str(s['not finite']) + ' / ' + str(s['unreadable']):<12}{g['valid_not_used']:>14}"
                      f"{mean_used:>16}{('-' if published is None else f'{published:.2f}'):>11}  {same:<5}{mean_all:>16}  "
                      f"{stamp_of(g['last_used'])}", flush=True)
                if g["used"] < N_RUNS:
                    notes.append(f"{env} {config}: only {g['used']} valid runs")
                if same == "NO":
                    notes.append(f"{env} {config}: the 30 selected today give mean {g['mean_used']:.2f}, published {published:.2f} "
                                 f"(the set of folders has changed since the extraction)")
                other = g.get("used_with_other_folder_name") or []
                if other:
                    notes.append(f"{env} {config}: {len(other)} of the runs used come from folders not named <env>_<config>_<start time> "
                                 f"(they are sorted by name, not by start time): {', '.join(other)}")
                repeated = g.get("run_numbers_used_more_than_once") or []
                if repeated:
                    notes.append(f"{env} {config}: run numbers that enter more than once among the runs used: {', '.join(repeated)}")

    print("\nNotes:")
    for line in notes or ["none"]:
        print("  - " + line)

    print("\nRuns skipped because the best score is not finite (only those before the 30th run used):")
    print(f"  {'environment':<16}{'config':<9}{'start time':<17}{'gen':>4}  {'stored best':<12}{'best policy':<12}"
          f"{'entries with a reward / entries':>32}{'code prompts':>14}{'fix prompts':>13}{'vision prompts':>16}")
    shown = 0
    for g in groups:
        for item in g["skipped_not_finite"]:
            shown += 1
            entries = "not read" if item["entries"] is None else f"{item['entries_with_finite_reward']} / {item['entries']}"
            p = item["prompt_files"]
            print(f"  {g['env']:<16}{g['config']:<9}{stamp_of(item['folder']):<17}{item['generation']:>4}  {item['best_reward_ever']:<12}"
                  f"{('stored' if item['has_best_policy'] else 'none'):<12}{entries:>32}{p['code']:>14}{p['fix_errors']:>13}{p['analyze_video']:>16}")
    if not shown:
        print("  none")
    per_group = [(g["env"], g["config"], len(g["skipped_not_finite"])) for g in groups if g["skipped_not_finite"]]
    print("Count per group: " + ("; ".join(f"{e} {c} {n}" for e, c, n in per_group) if per_group else "none"))
    unused = [(g["env"], g["config"], g["valid_not_used"]) for g in groups if g["valid_not_used"]]
    print("Valid runs beyond the 30th: " + ("; ".join(f"{e} {c} {n}" for e, c, n in unused) if unused else "none"))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"ecpg_selection_replay_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out_path.write_text(json.dumps({"outputs": args.outputs, "n_runs": N_RUNS, "groups": groups, "notes": notes}, indent=1))
    print(f"\nSaved (with the list of the 30 folders of every group): {out_path}")


if __name__ == "__main__":
    main()
