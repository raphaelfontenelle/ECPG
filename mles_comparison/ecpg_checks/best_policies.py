#!/usr/bin/env python3
"""The five best ECPG policies on the evaluation seeds (42 to 62) and on the held-out seeds (100 to 120).

Protocol of Appendix B of the thesis: ECPG executor, NumPy seeded with 42 before the policy is built.
Run it under two MuJoCo versions to see the dependence of HalfCheetah-v5 on the physics engine that
Section 3.4 of the paper states (2,855.76 under MuJoCo 3.3.7, 2,762.08 under MuJoCo 3.14).

  python ecpg_checks/best_policies.py --out checks/best_policies_<label>.json
"""

import argparse
import json
import statistics
from pathlib import Path

import executor_protocol as ep

parser = argparse.ArgumentParser()
parser.add_argument("--ecpg", default=str(Path(__file__).resolve().parents[2]),
                    help="the ECPG repository (default: the one that holds this folder)")
parser.add_argument("--out", required=True)
args = parser.parse_args()

results = {}
for env_name in ep.ENVIRONMENTS:
    Policy = ep.load(Path(ep.policy_file(args.ecpg, env_name)).read_text())
    results[env_name] = {"policy_file": Path(ep.policy_file(args.ecpg, env_name)).name}
    for label, first in (("evaluation", 42), ("held_out", 100)):
        returns = ep.block(env_name, Policy, first, rng_seed=42)
        results[env_name][label] = {"median": statistics.median(returns), "mean": statistics.mean(returns),
                                    "min": min(returns), "max": max(returns), "returns": returns}
    print(f"{env_name:<16} evaluation median {results[env_name]['evaluation']['median']:>10.2f}   "
          f"held-out median {results[env_name]['held_out']['median']:>10.2f}")
Path(args.out).write_text(json.dumps({"versions": ep.versions(), "protocol": "ECPG executor, numpy.random.seed(42) before the policy is built",
                                      "results": results}, indent=1))
print("versions:", ep.versions())
