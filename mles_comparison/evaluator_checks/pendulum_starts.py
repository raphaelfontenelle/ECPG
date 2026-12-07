#!/usr/bin/env python3
"""Pendulum-v1: the stored returns of both seed blocks, split by the initial angle of the episode.

Why: the held-out block (seeds 100 to 120) has many more starts far from the upright position than the
evaluation block (seeds 42 to 62), and such starts are expensive for every controller. This script reads
the initial angle of each seed from the environment and counts, for ECPG prop and for each MLES condition,
how many stored episode returns are above the success level (-150) among the starts up to 2.1 rad and
among the starts above it. The threshold of 2.1 rad is the one used for the best policy in the paper.

It reads only results/analysis/ and writes one JSON file. No policy is run: the returns are the stored ones.

  python3 evaluator_checks/pendulum_starts.py --out checks/pendulum_starts_<date>.json

The initial angles were read with gymnasium 1.3.0 and numpy 1.26.4.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ENV_ID, THRESHOLD, SUCCESS = "Pendulum-v1", 2.1, -150.0
BLOCKS = {"evaluation": list(range(42, 63)), "heldout": list(range(100, 121))}


def newest(folder: Path, pattern: str, accept) -> tuple:
    for path in sorted(folder.glob(pattern), reverse=True):
        doc = json.loads(path.read_text())
        if accept(doc):
            return path.name, doc
    raise SystemExit(f"no file {pattern} under {folder}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", default=str(ROOT / "results"), help="the results folder of the pack")
    parser.add_argument("--out", required=True, help="JSON file to write")
    args = parser.parse_args()
    analysis = Path(args.results) / "analysis"

    env = gym.make(ENV_ID)
    angle = {}
    for seeds in BLOCKS.values():
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            angle[seed] = abs(math.atan2(float(obs[1]), float(obs[0])))
    env.close()

    sources, groups = {}, {}
    sources["ecpg"], doc = newest(analysis, "ecpg_heldout_*.json", lambda d: bool(d.get("runs")))
    runs = [r for r in doc["runs"] if r["env"] == ENV_ID]
    for budget in ("matched", "full"):                       # the ECPG policies are the same at both budgets
        groups[("ECPG prop", budget)] = [(r["evaluation_block"]["returns"], r["heldout"]["returns"]) for r in runs]
    for budget, pattern, accept in (("full", "heldout_2*.json", lambda d: not d.get("record_caps") and not d.get("list_only")),
                                    ("matched", "heldout_cap_*.json", lambda d: bool(d.get("record_caps")) and not d.get("list_only"))):
        sources[budget], doc = newest(analysis, pattern, accept)
        for r in doc["runs"]:
            if r["env"] == ENV_ID and r.get("counted"):
                groups.setdefault((f"MLES {r['cond']}", budget), []).append((r["evaluation_rerun_returns"], r["heldout"]["returns"]))

    table = []
    for (name, budget), pairs in sorted(groups.items()):
        row = {"group": name, "budget": budget, "runs": len(pairs)}
        for index, (block, seeds) in enumerate(BLOCKS.items()):
            for label, keep in (("up_to_threshold", lambda s: angle[s] <= THRESHOLD), ("above_threshold", lambda s: angle[s] > THRESHOLD)):
                values = [returns[index][i] for returns in pairs for i, s in enumerate(seeds) if keep(s)]
                row[f"{block}_{label}"] = {"episodes": len(values), "above_success_level": int(sum(v > SUCCESS for v in values)),
                                           "mean_return": float(np.mean(values)), "median_return": float(np.median(values))}
        table.append(row)

    out = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "versions": {"gymnasium": gym.__version__, "numpy": np.__version__},
           "environment": ENV_ID, "threshold_rad": THRESHOLD, "success_level": SUCCESS, "sources": sources,
           "blocks": {block: {"seeds": [seeds[0], seeds[-1]], "initial_angle_abs_rad": {str(s): angle[s] for s in seeds},
                              "starts_above_threshold": [s for s in seeds if angle[s] > THRESHOLD]} for block, seeds in BLOCKS.items()},
           "groups": table}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    for block, b in out["blocks"].items():
        far = b["starts_above_threshold"]
        print(f"{block}: {len(far)} of 21 starts above {THRESHOLD} rad (seeds {far}); smallest of them {min(angle[s] for s in far):.3f} rad")
    for row in table:
        if row["budget"] == "matched":
            cells = [f"{row[k]['above_success_level']}/{row[k]['episodes']}" for k in
                     ("evaluation_up_to_threshold", "heldout_up_to_threshold", "evaluation_above_threshold", "heldout_above_threshold")]
            print(f"{row['group']:<10} matched budget: up to the threshold {cells[0]} -> {cells[1]}; above it {cells[2]} -> {cells[3]}")
    print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
