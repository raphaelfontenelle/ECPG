#!/usr/bin/env python3
"""Numbers that the paper gives in the running text of the MLES comparison and that no other table file prints.

Reads   results/                           through build_tables.load(), plus the evaluation records of each run
        checks/ecpg_published_cost_*.json  prompt files (LLM calls) of the published ECPG runs
        checks/pendulum_starts_*.json      the stored Pendulum-v1 returns by initial angle
                                           (evaluator_checks/pendulum_starts.py)
        checks/seeding_check_*.json        the ECPG policies under the seeding rule and the action rule of the
                                           MLES-side evaluators (evaluator_checks/seeding_check.py)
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
from build_tables import CONDITIONS, ENVS, RESULTS, SUCCESS, holm, load, wilcoxon_p  # noqa: E402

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
    name_seeding, seeding = newest("seeding_check_*.json")
    out = ["# ECPG and MLES: numbers of the running text", "",
           f"Built by `stats/build_text_numbers.py` from `results/` (`{files['matched']}`, `{files['full']}`, `{files['ecpg']}`, "
           f"`mles_runs.csv` and the evaluation records of each run), `checks/{name_cost}`, `checks/{name_starts}` and "
           f"`checks/{name_seeding}`.", ""]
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
            p = wilcoxon_p(a, b)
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
    # ------------------------------------------------------------------ 5. seeding rule and action rule
    v = seeding["versions"]
    say("## 5. The ECPG policies under the seeding rule and the action rule of the MLES-side evaluators")
    say("")
    say(f"Source: `checks/{name_seeding}`, made by `evaluator_checks/seeding_check.py` (python {v['python']}, gymnasium {v['gymnasium']}, "
        f"numpy {v['numpy']}, Box2D {v['Box2D']}).")
    say("")
    say("Besides the no-op step, the evaluators of the two sides differ in two rules. The MLES-side evaluators seed numpy's and Python's "
        "generators with the episode seed before every episode; the ECPG executor seeds nothing during a block (the comparison seeded the "
        "generators with 42 once, before the policy was built). The MLES-side LunarLander-v3 evaluator fails a program that returns an action "
        "outside 0 to 3, and the Pendulum-v1 one fails on a torque that is not finite; the ECPG executor clips the action (a torque beyond "
        "-2 to 2 is clipped on both sides). None of the best MLES programs draws random numbers or returned an invalid action "
        "(`stats/noop_step.md`), so the two rules cannot change an MLES score. Below, the best policy of each of the 30 published ECPG prop "
        "runs per environment, on both seed blocks: \"as compared\" is the loop of the comparison, \"seeded before every episode\" the same loop "
        "with the MLES-side seeding.")
    say("")
    say("| Environment | Policies | Mention `random` | A return changes with the seeding | Returned an action that fails on the MLES side | "
        "Returned a torque beyond -2 to 2 (clipped on both sides) |")
    say("|---|--:|--:|--:|--:|--:|")
    median = lambda values: float(np.median(values))  # noqa: E731
    blocks_of = ("evaluation", "heldout")
    block_name = {"evaluation": "evaluation (42 to 62)", "heldout": "held-out (100 to 120)"}
    moved_runs = {}
    for env in ENVS:
        group = sorted((q for q in seeding["policies"] if q["environment"] == env), key=lambda q: q["run"])
        assert len(group) == 30, env
        moved = [q for q in group if any(q[b]["as_compared"]["returns"] != q[b]["per_episode"]["returns"] for b in blocks_of)]
        by_seed = [q for q in group if q["mentions_random"] and any(
            returns != q[b]["as_compared"]["returns"] for b in blocks_of for returns in q[b]["other_seeds"].values())]
        assert {q["run"] for q in moved} == {q["run"] for q in by_seed}, env
        assert all(q["mentions_random"] for q in moved), env
        moved_runs[env] = moved
        outside = sum(any(q[b]["as_compared"]["outside_range"] for b in blocks_of) for q in group)
        not_finite = sum(any(q[b]["as_compared"]["not_finite"] for b in blocks_of) for q in group)
        fails, clipped = (outside, "not applicable") if env == "LunarLander-v3" else (not_finite, str(outside))
        say(f"| {env} | {len(group)} | {sum(q['mentions_random'] for q in group)} | {len(moved)} | {fails} | {clipped} |")
    say("")
    say("The policies whose returns change with the seeding are the same ones whose returns change when the generators are seeded once with "
        "0 to 9 in place of 42. In the other policies that mention `random`, the 21 returns of both blocks are the same under every seeding "
        "tried: no draw reaches the action in these episodes.")
    say("")
    say("Scores of the ECPG group and tests against MLES at the matched budget (Mann-Whitney, two-sided; Holm over the four planned tests, "
        "on the evaluation seeds):")
    say("")
    say("| Environment | Seeds | Seeding of the ECPG policies | ECPG mean | ECPG runs at the success level | A: p (Holm) | B: p (Holm) |")
    say("|---|---|---|--:|--:|--:|--:|")
    rows5, raw = [], {}
    for mode, label in (("as_compared", "as compared"), ("per_episode", "before every episode")):
        for env in ENVS:
            ok, _ = SUCCESS[env]
            group = sorted((q for q in seeding["policies"] if q["environment"] == env), key=lambda q: q["run"])
            for b in blocks_of:
                scores = [median(q[b][mode]["returns"]) for q in group]
                cells = {}
                for cond in CONDITIONS:
                    other = [r["best"] if b == "evaluation" else r["held"] for r in mles[("matched", cond, env)]]
                    cells[cond] = float(stats.mannwhitneyu(other, scores, alternative="two-sided").pvalue)
                    if b == "evaluation":
                        raw[(mode, cond, env)] = cells[cond]
                rows5.append((env, b, mode, label, mean(scores), sum(bool(ok(x)) for x in scores), cells))
    adjusted = {mode: holm({k[1:]: p for k, p in raw.items() if k[0] == mode}) for mode in ("as_compared", "per_episode")}
    for env, b, mode, label, group_mean, won, cells in sorted(rows5, key=lambda r: (ENVS.index(r[0]), blocks_of.index(r[1]), r[2] != "as_compared")):
        shown = [f"{cells[cond]:.4f}" + (f" ({adjusted[mode][(cond, env)]:.4f})" if b == "evaluation" else "") for cond in CONDITIONS]
        say(f"| {env} | {block_name[b]} | {label} | {group_mean:.2f} | {won} of 30 | {shown[0]} | {shown[1]} |")
    say("")
    say("The policies whose returns change with the seeding, by score (median of the 21 returns; the last column is the range of the score "
        "over the ten other seeds):")
    say("")
    say("| Environment | Run | Seeds | As compared | Seeded before every episode | Generators seeded once with 0 to 9 |")
    say("|---|--:|---|--:|--:|--:|")
    for env in ENVS:
        for q in moved_runs[env]:
            for b in blocks_of:
                others = [median(returns) for returns in q[b]["other_seeds"].values()]
                say(f"| {env} | {q['run']} | {block_name[b]} | {median(q[b]['as_compared']['returns']):.2f} | "
                    f"{median(q[b]['per_episode']['returns']):.2f} | {min(others):.2f} to {max(others):.2f} |")
    say("")
    exact = seeding["stored_returns_must_be_equal_for"]
    say(f"Check against the returns stored by the cluster. {' and '.join(exact)}: the returns as compared are equal to the stored ones "
        f"(largest difference {seeding['largest_difference_from_stored'][exact[0]]:g}). Pendulum-v1: the machine of this check, with the same "
        "library versions, reproduces the stored returns only approximately, in the last digits for most policies and by more for the "
        "policies that never settle (the cause was not investigated):")
    say("")
    say("| Seeds | Policies whose 21 returns are within 0.00001 of the stored ones | Policies whose score is within 0.00001 | "
        "Largest difference of a score | Group mean, stored | Group mean, as compared here |")
    say("|---|--:|--:|--:|--:|--:|")
    group = sorted((q for q in seeding["policies"] if q["environment"] == "Pendulum-v1"), key=lambda q: q["run"])
    stored_mean = {"evaluation": mean([r["rerun"] for r in ecpg["Pendulum-v1"]]), "heldout": mean([r["held"] for r in ecpg["Pendulum-v1"]])}
    for b in blocks_of:
        say(f"| {block_name[b]} | {sum(q[b]['largest_difference_from_stored'] <= 1e-5 for q in group)} of 30 | "
            f"{sum(q[b]['difference_of_the_median_from_stored'] <= 1e-5 for q in group)} of 30 | "
            f"{max(q[b]['difference_of_the_median_from_stored'] for q in group):.2f} | {stored_mean[b]:.2f} | "
            f"{mean([median(q[b]['as_compared']['returns']) for q in group]):.2f} |")
    say("")
    say("The two seeding rules are compared on returns computed in the same run of the script. What is not measured: what a search would "
        "find under the rules of the other side; the numbers above are for the policies the runs produced.")
    say("")
    target = ROOT / "stats" / "text_numbers.md"
    target.write_text("\n".join(out) + "\n")
    print(f"written: {target}")


if __name__ == "__main__":
    main()
