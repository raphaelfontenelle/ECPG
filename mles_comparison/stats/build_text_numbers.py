#!/usr/bin/env python3
"""Numbers that the paper gives in the running text of the MLES comparison and that no other table file prints.

Reads   results/                           through build_tables.load(), plus the evaluation records of each run
        checks/ecpg_published_cost_*.json  prompt files (LLM calls) of the published ECPG runs
        checks/pendulum_starts_*.json      the stored Pendulum-v1 returns by initial angle
                                           (evaluator_checks/pendulum_starts.py)
Writes  stats/text_numbers.md

  python3 stats/build_text_numbers.py

The newest file of each kind is used. Conventions as in build_tables.py. Needs numpy and scipy.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_tables import CONDITIONS, ENVS, RESULTS, SUCCESS, load  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT / "checks"


def newest(pattern: str) -> tuple:
    found = sorted(CHECKS.glob(pattern))
    if not found:
        raise SystemExit(f"No file {pattern} under {CHECKS}")
    return found[-1].name, json.loads(found[-1].read_text())


def fisher(a: int, n: int, b: int, m: int) -> float:
    return float(stats.fisher_exact([[a, n - a], [b, m - b]])[1])


def mean(values) -> float:
    return float(np.mean(values))


def main() -> None:
    mles, ecpg, cost, caps, files = load()
    name_cost, published = newest("ecpg_published_cost_*.json")
    name_starts, starts = newest("pendulum_starts_*.json")
    out = ["# ECPG and MLES: numbers of the running text", "",
           f"Built by `stats/build_text_numbers.py` from `results/` (`{files['matched']}`, `{files['full']}`, `{files['ecpg']}`, "
           f"`mles_runs.csv` and the evaluation records of each run), `checks/{name_cost}` and `checks/{name_starts}`.", ""]
    say = out.append

    # ------------------------------------------------------------------ 1. budget
    say("## 1. Candidate programs and LLM calls per run")
    say("")
    say("ECPG prop, the 30 published runs of each environment (prompt files of each kind):")
    say("")
    say("| Environment | Code versions: mean | lowest | highest | Code-model calls (versions and fixes) | Vision-model calls | All LLM calls |")
    say("|---|--:|--:|--:|--:|--:|--:|")
    for env in ENVS:
        runs = [r for r in published["runs"] if r["env"] == env and r["config"] == "prop"]
        assert len(runs) == 30, env
        versions = [r["code_versions"] for r in runs]
        say(f"| {env} | {mean(versions):,.1f} | {min(versions):,} | {max(versions):,} | {mean([r['code_calls'] for r in runs]):,.1f} | "
            f"{mean([r['vision_calls'] for r in runs]):,.1f} | {mean([r['all_calls'] for r in runs]):,.1f} |")
    say("")
    say("MLES, the 10 counted runs of each condition (the record cutoff is the mean number of ECPG code versions):")
    say("")
    say("| Condition | Environment | Sample budget | Evaluation records: mean | lowest | highest | With a score | Record cutoff | With a score within the cutoff | "
        "Runs whose best program within the cutoff is not the best of the whole run | LLM calls: mean |")
    say("|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    for env in ENVS:
        both = {"records": [], "scored": []}
        for cond in CONDITIONS:
            rows = cost[(cond, env)]
            cap = int(rows[0]["record_cap"])
            assert cap == caps[env], (env, cap)
            within = []
            for r in rows:
                folder = RESULTS / "mles" / cond / env / r["folder"]
                with gzip.open(folder / "evaluations.jsonl.gz", "rt") as handle:
                    records = [json.loads(line) for line in handle]
                assert len(records) == int(r["records"]), r["folder"]
                within.append(sum(x.get("median_return") is not None for x in records[:cap]))
            records = [int(r["records"]) for r in rows]
            scored = [int(r["records_with_score"]) for r in rows]
            both["records"] += records
            both["scored"] += scored
            changed = sum(r["best_sha1"] != r["best_sha1_within_cap"] for r in rows)
            say(f"| {cond} | {env} | {int(rows[0]['sample_budget']):,} | {mean(records):,.1f} | {min(records):,} | {max(records):,} | {mean(scored):,.1f} | "
                f"{cap:,} | {mean(within):,.1f} | {changed} of {len(rows)} | {mean([int(r['llm_calls']) for r in rows]):,.1f} |")
        say(f"| A and B | {env} | | {mean(both['records']):,.1f} | {min(both['records']):,} | {max(both['records']):,} | {mean(both['scored']):,.1f} | | | | |")
    say("")
    for env in ENVS:
        versions = mean([r["code_versions"] for r in published["runs"] if r["env"] == env and r["config"] == "prop"])
        records = mean([int(r["records"]) for cond in CONDITIONS for r in cost[(cond, env)]])
        say(f"- {env}: {records:,.1f} MLES evaluation records per run against {versions:,.1f} ECPG code versions, {100 * (records / versions - 1):.0f}% more.")
    say("")

    # ------------------------------------------------------------------ 2. success rates
    env = "Pendulum-v1"
    ok, label = SUCCESS[env]
    e_ok = sum(bool(ok(r["best"])) for r in ecpg[env])
    say("## 2. Runs at the success level on Pendulum-v1 (matched budget, evaluation seeds)")
    say("")
    say(f"Success level: {label}. ECPG prop: {e_ok} of {len(ecpg[env])} runs.")
    say("")
    say("| Group | Runs at the success level | Fisher exact p against ECPG prop |")
    say("|---|--:|--:|")
    pooled = [0, 0]
    for cond, name in CONDITIONS.items():
        rows = mles[("matched", cond, env)]
        k = sum(bool(ok(r["best"])) for r in rows)
        pooled[0] += k
        pooled[1] += len(rows)
        say(f"| {name} | {k} of {len(rows)} | {fisher(k, len(rows), e_ok, len(ecpg[env])):.4f} |")
    say(f"| both conditions pooled (not planned) | {pooled[0]} of {pooled[1]} | {fisher(pooled[0], pooled[1], e_ok, len(ecpg[env])):.4f} |")
    say("")
    say(f"What a group of 10 runs can show against {e_ok} of {len(ecpg[env])}: " + "; ".join(
        f"{k} of 10 gives p = {fisher(k, 10, e_ok, len(ecpg[env])):.3f}" for k in (10, 4, 3)) + ".")
    say("")

    # ------------------------------------------------------------------ 3. drop at the matched budget
    say("## 3. Drop from the evaluation seeds to the held-out seeds at the matched budget")
    say("")
    say("| Group | Environment | Mean on 42+e | Mean on 100+e | Mean drop | Wilcoxon signed-rank p | Runs at the success level on 42+e | Of these, also on 100+e |")
    say("|---|---|--:|--:|--:|--:|--:|--:|")
    for env in ENVS:
        ok, _ = SUCCESS[env]
        groups = [("ECPG prop (rerun)", [(r["rerun"], r["held"]) for r in ecpg[env]])]
        groups += [(name, [(r["best"], r["held"]) for r in mles[("matched", cond, env)]]) for cond, name in CONDITIONS.items()]
        for name, pairs in groups:
            a, b = [x for x, _ in pairs], [y for _, y in pairs]
            p = float(stats.wilcoxon(a, b).pvalue)
            won = [(x, y) for x, y in pairs if ok(x)]
            say(f"| {name} | {env} | {mean(a):.2f} | {mean(b):.2f} | {mean(a) - mean(b):.2f} | {p:.2g} | {len(won)} of {len(pairs)} | "
                f"{sum(bool(ok(y)) for _, y in won)} |")
    say("")
    say("For ECPG the 42+e column is the re-evaluation of the best policy of each run. The same table at the full budget is in `stats/tables.md`.")
    say("")

    # ------------------------------------------------------------------ 4. Pendulum starts
    say("## 4. Pendulum-v1: stored episode returns by the initial angle of the episode")
    say("")
    blocks = starts["blocks"]
    far = {b: len(blocks[b]["starts_above_threshold"]) for b in blocks}
    smallest = min(blocks["heldout"]["initial_angle_abs_rad"][str(s)] for s in blocks["heldout"]["starts_above_threshold"])
    say(f"Starts with an initial angle above {starts['threshold_rad']} rad: {far['evaluation']} of 21 on the evaluation seeds "
        f"(seeds {', '.join(map(str, blocks['evaluation']['starts_above_threshold']))}) and {far['heldout']} of 21 on the held-out seeds; "
        f"the smallest of the latter is at {smallest:.3f} rad. Episodes with a return above {starts['success_level']:.0f}, all runs of a group pooled:")
    say("")
    say("| Group | Budget | Up to the threshold, 42+e | Up to the threshold, 100+e | Above it, 42+e | Above it, 100+e |")
    say("|---|---|--:|--:|--:|--:|")
    totals = {"evaluation_above_threshold": [0, 0], "heldout_above_threshold": [0, 0]}
    for row in sorted(starts["groups"], key=lambda r: (r["budget"] != "matched", r["group"])):
        cells = []
        for key in ("evaluation_up_to_threshold", "heldout_up_to_threshold", "evaluation_above_threshold", "heldout_above_threshold"):
            c = row[key]
            share = f" = {100 * c['above_success_level'] / c['episodes']:.1f}%" if "up_to" in key else ""
            cells.append(f"{c['above_success_level']}/{c['episodes']}{share}")
            if row["budget"] == "matched" and key in totals:
                totals[key][0] += c["above_success_level"]
                totals[key][1] += c["episodes"]
        say(f"| {row['group']} | {row['budget']} | " + " | ".join(cells) + " |")
    say("")
    say(f"Above the threshold, the three groups together at the matched budget: {totals['evaluation_above_threshold'][0]} of "
        f"{totals['evaluation_above_threshold'][1]} episodes on the evaluation seeds and {totals['heldout_above_threshold'][0]} of "
        f"{totals['heldout_above_threshold'][1]} on the held-out seeds. The ECPG policies are the same at both budgets. These shares are descriptive.")
    say("")
    target = ROOT / "stats" / "text_numbers.md"
    target.write_text("\n".join(out) + "\n")
    print(f"written: {target}")


if __name__ == "__main__":
    main()
