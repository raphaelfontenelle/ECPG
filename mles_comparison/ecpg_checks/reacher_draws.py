#!/usr/bin/env python3
"""The random term of the best Reacher-v5 policy: how much of the score is the draw?

The policy draws an untrained projection (weights and bias) in its constructor and blends its output
into the control signal with weight 0.7. This script evaluates the policy on the evaluation seeds for
many draws of that projection (NumPy seeds 0, 1, 2, ...), and once without it (weights and bias zero).
The recorded score of the policy, from an unseeded draw, is -5.43.

  python ecpg_checks/reacher_draws.py --out checks/reacher_draws_<date>.json
"""

import argparse
import json
import statistics
from pathlib import Path

import executor_protocol as ep

RECORDED = -5.43
ZEROED = (("self.weights = np.random.normal(0, 0.1, (10, 2))", "self.weights = np.zeros((10, 2))"),
          ("self.bias = np.random.normal(0, 0.1, (2,))", "self.bias = np.zeros((2,))"))

parser = argparse.ArgumentParser()
parser.add_argument("--ecpg", default=str(Path(__file__).resolve().parents[2]),
                    help="the ECPG repository (default: the one that holds this folder)")
parser.add_argument("--out", required=True)
parser.add_argument("--draws", type=int, default=200)
args = parser.parse_args()

source = Path(ep.policy_file(args.ecpg, "Reacher-v5")).read_text()
without = source
for old, new in ZEROED:
    if without.count(old) != 1:
        raise SystemExit(f"Line not found exactly once in the policy: {old}")
    without = without.replace(old, new)
Policy, NoTerm = ep.load(source), ep.load(without, "policy_without_term")

medians = [statistics.median(ep.block("Reacher-v5", Policy, 42, rng_seed=seed)) for seed in range(args.draws)]
out = {
    "versions": ep.versions(),
    "protocol": "ECPG executor, evaluation seeds 42 to 62, numpy.random.seed(s) before the policy is built",
    "draws": args.draws,
    "block_median_by_numpy_seed": medians,
    "median_of_block_medians": statistics.median(medians), "mean": statistics.mean(medians),
    "best": max(medians), "worst": min(medians),
    "recorded": RECORDED,
    "draws_at_recorded_or_better": sum(m >= RECORDED for m in medians),
    "seed_42": {"evaluation": statistics.median(ep.block("Reacher-v5", Policy, 42, rng_seed=42)),
                "held_out": statistics.median(ep.block("Reacher-v5", Policy, 100, rng_seed=42))},
    "without_the_term": {"evaluation": statistics.median(ep.block("Reacher-v5", NoTerm, 42, rng_seed=42)),
                         "held_out": statistics.median(ep.block("Reacher-v5", NoTerm, 100, rng_seed=42))},
}
out["draws_better_than_without_the_term"] = sum(m > out["without_the_term"]["evaluation"] for m in medians)
Path(args.out).write_text(json.dumps(out, indent=1))
print({k: v for k, v in out.items() if k != "block_median_by_numpy_seed"})
