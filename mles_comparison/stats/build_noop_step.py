#!/usr/bin/env python3
"""Build the tables of the no-op step check from the files under checks/ and results/.

Reads   checks/noop_step_best_*.json      the compared LunarLander-v3 programs with and without the no-op step
                                          (evaluator_checks/noop_step_best.py)
        checks/noop_step_sample_*.json    a random sample of the programs the MLES runs evaluated
                                          (evaluator_checks/noop_step_sample.py)
        results/                          the scores of the comparison, through build_tables.load()
Writes  stats/noop_step.md

  python3 stats/build_noop_step.py

The newest file of each kind is used. Conventions as in build_tables.py: score of a program on a block =
median of its 21 returns; success = 200 or more; Mann-Whitney U two-sided between groups; Holm over the
four planned tests; Fisher exact test on the runs at the success level; Cohen's d with the pooled standard
deviation; Wilcoxon signed-rank for paired scores, by wilcoxon_p of build_tables.py (zero differences
dropped; exact for the groups of 10 runs; normal approximation for the 30 ECPG runs, which have zero
differences, and for the sample of section 6). Needs numpy and scipy.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_tables import cohen_d, holm, load, wilcoxon_p  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT / "checks"
ENV = "LunarLander-v3"
OTHER = "Pendulum-v1"
WITH, WITHOUT, REPEATED = "with_step", "without_step", "with_step_first_previous_state_repeated"
BLOCK_NAME = {"evaluation": "evaluation (42 to 62)", "heldout": "held-out (100 to 120)"}
BUDGETS = ("matched", "full")
SUCCESS = 200.0


def newest(pattern: str) -> tuple:
    found = sorted(CHECKS.glob(pattern))
    if not found:
        raise SystemExit(f"No file {pattern} under {CHECKS}")
    return found[-1].name, json.loads(found[-1].read_text())


def score(returns) -> float:
    return float(np.median(returns))


def mw(a, b) -> float:
    return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)


def wins(values) -> int:
    return int(sum(v >= SUCCESS for v in values))


def fisher(a, b) -> float:
    return float(stats.fisher_exact([[wins(a), len(a) - wins(a)], [wins(b), len(b) - wins(b)]])[1])


def paired(a, b) -> float:
    return wilcoxon_p(a, b)


def p4(p: float) -> str:
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def p3(p: float) -> str:
    return "n/a" if np.isnan(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def signs(a, b) -> str:
    d = np.asarray(b, float) - np.asarray(a, float)
    return f"{int((d < 0).sum())} / {int((d > 0).sum())} / {int((d == 0).sum())}"


def main() -> None:
    best_name, best = newest("noop_step_best_*.json")
    sample_name, sample = newest("noop_step_sample_*.json")
    scores, ecpg_scores, _, caps, _ = load()
    mles = {(b, c): sorted((e for e in best["mles"] if e["budget"] == b and e["condition"] == c), key=lambda e: e["run"])
            for b in BUDGETS for c in "AB"}
    ecpg = sorted(best["ecpg"], key=lambda e: e["run"])

    def m(budget, cond, block, mode):
        return [score(e[block][mode]) for e in mles[(budget, cond)]]

    def g(block, mode):
        return [score(e[block][mode]) for e in ecpg]

    # the scores with the step (MLES) and without it (ECPG) must be the scores of the comparison
    for (budget, cond), rows in mles.items():
        table = scores[(budget, cond, ENV)]
        assert [e["run"] for e in rows] == [r["run"] for r in table]
        assert all(abs(a - r["best"]) < 1e-9 for a, r in zip(m(budget, cond, "evaluation", WITH), table)), (budget, cond)
        assert all(abs(a - r["held"]) < 1e-9 for a, r in zip(m(budget, cond, "heldout", WITH), table)), (budget, cond)
    assert all(abs(a - r["rerun"]) < 1e-9 for a, r in zip(g("evaluation", WITHOUT), ecpg_scores[ENV]))
    assert all(abs(a - r["held"]) < 1e-9 for a, r in zip(g("heldout", WITHOUT), ecpg_scores[ENV]))
    assert not best["problems"] and not sample["problems"]

    def planned(budget, a, b, reference, pendulum_reference) -> dict:
        """Holm over the four planned tests; the two Pendulum-v1 tests are those of the comparison."""
        raw = {"A": mw(a, reference), "B": mw(b, reference)}
        for cond in "AB":
            raw[f"{cond} {OTHER}"] = mw([r["best"] for r in scores[(budget, cond, OTHER)]],
                                        [r[pendulum_reference] for r in ecpg_scores[OTHER]])
        return holm(raw)

    v = best["versions"]
    out = ["# The no-op step of the MLES-side LunarLander-v3 evaluator, measured on the compared programs", "",
           "Built by `stats/build_noop_step.py` from `checks/" + best_name + "`, `checks/" + sample_name
           + "` and `results/`. Do not edit by hand.", "",
           "The evaluator of the MLES runs takes one no-op step (action 0) before the program acts and counts the "
           "reward of that step. The authors' moon-lander task takes the same step and leaves its reward out of the "
           "sum. The ECPG executor has no such step. Below, \"with the step\" is the evaluator of the MLES runs and "
           "\"without the step\" is the same loop without it, which is how the ECPG executor starts an episode.", "",
           f"Score of a program on a seed block: the median of its 21 returns. Success level: {SUCCESS:.0f} or more. "
           f"Matched budget: the best program among the first {caps[ENV]} evaluation records of each MLES run.", ""]

    # ------------------------------------------------------------------ 1
    first = [x for rows in mles.values() for e in rows for block in BLOCK_NAME for x in e[block]["reward_of_step"]]
    distinct = {e["sha1"]: e for rows in mles.values() for e in rows}
    out += ["## 1. Checks", "",
            f"- Library versions of the runs: gymnasium {v['gymnasium']}, numpy {v['numpy']}, Box2D {v['Box2D']}, "
            f"Python {v['python']} (the first three are those of the comparison).",
            f"- MLES: {sum(len(r) for r in mles.values())} program files, {best['distinct_mles_programs']} distinct "
            f"programs. Largest difference between the returns with the step and the returns stored in "
            f"`results/analysis/`: {best['largest_difference_from_stored_returns']['mles']:g}.",
            f"- ECPG: {len(ecpg)} policies. Largest difference between the returns without the step and the stored "
            f"returns: {best['largest_difference_from_stored_returns']['ecpg']:g}.",
            f"- Blocks that failed, with or without the step: {len(best['problems'])}. An invalid action fails a block "
            "in the MLES-side loop, so no best program returned one.",
            f"- Of the {len(distinct)} distinct best MLES programs, {sum(e['mentions_random'] for e in distinct.values())} "
            f"mention `random` and {sum(e['keeps_state_between_calls'] for e in distinct.values())} keep state between "
            "calls (a `global` statement or an attribute set on the function).",
            f"- Reward of the no-op step in the {len(first):,} MLES episodes with the step: {min(first):.2f} to "
            f"{max(first):.2f}, median {np.median(first):.2f}.", ""]

    # ------------------------------------------------------------------ 2
    out += ["## 2. What the step is worth for a program", "",
            "\"Own\" is the evaluator the program was evolved in (MLES: with the step; ECPG: without it), \"other\" "
            "the other one. Mean and median are taken over the runs of the group.", "",
            "| Programs | Seeds | Mean score, own | Mean score, other | Mean change | Median change | Runs lower / higher / same | Wilcoxon p |",
            "|---|---|--:|--:|--:|--:|--:|--:|"]
    groups = [(f"MLES {c}, {b} budget (10 runs)", lambda block, mode, b=b, c=c: m(b, c, block, mode), WITH, WITHOUT)
              for b in BUDGETS for c in "AB"]
    groups.append(("ECPG prop (30 runs)", g, WITHOUT, WITH))
    for label, get, own, other in groups:
        for block in BLOCK_NAME:
            a, b = np.array(get(block, own)), np.array(get(block, other))
            out.append(f"| {label} | {BLOCK_NAME[block]} | {a.mean():.2f} | {b.mean():.2f} | {(b - a).mean():+.2f} | "
                       f"{np.median(b - a):+.2f} | {signs(a, b)} | {p3(paired(a, b))} |")
    out += ["", "The step changes two things for an MLES program: the episode starts one frame later, and the first "
            "call receives a true previous state (without the step the first call receives the same state twice). "
            "With the step kept and the first previous state repeated:", "",
            "| Programs | Seeds | Mean score, with the step | Mean score, step kept and first previous state repeated | Runs with the same 21 returns |",
            "|---|---|--:|--:|--:|"]
    for budget in BUDGETS:
        for cond in "AB":
            for block in BLOCK_NAME:
                same = sum(e[block][WITH] == e[block][REPEATED] for e in mles[(budget, cond)])
                out.append(f"| MLES {cond}, {budget} budget | {BLOCK_NAME[block]} | {np.mean(m(budget, cond, block, WITH)):.2f} | "
                           f"{np.mean(m(budget, cond, block, REPEATED)):.2f} | {same} of 10 |")
    out.append("")

    # ------------------------------------------------------------------ 3
    out += ["## 3. MLES against ECPG under one evaluator", "",
            "Each line gives mean / median / runs at the success level of a group, and for each MLES condition "
            "against ECPG: Mann-Whitney p, Cohen's d, Fisher p. Holm is over the four planned tests (evaluation "
            "seeds); the two Pendulum-v1 tests are those of the comparison and are the two largest p in every line. "
            "The ECPG scores are the re-evaluated ones, the only ones that exist with the step.", "",
            "| Budget | Seeds | Evaluator | ECPG | MLES A | A against ECPG | MLES B | B against ECPG | Holm A | Holm B |",
            "|---|---|---|--:|--:|--:|--:|--:|--:|--:|"]

    def cell(values) -> str:
        return f"{np.mean(values):.2f} / {np.median(values):.2f} / {wins(values)} of {len(values)}"

    lines = (("as run (MLES with the step, ECPG without)", WITH, WITHOUT), ("both with the step", WITH, WITH),
             ("both without the step", WITHOUT, WITHOUT))
    for budget in BUDGETS:
        for block in BLOCK_NAME:
            for label, mode_m, mode_e in lines:
                e, a, b = g(block, mode_e), m(budget, "A", block, mode_m), m(budget, "B", block, mode_m)
                h = planned(budget, a, b, e, "rerun") if block == "evaluation" else None
                out.append(f"| {budget} | {BLOCK_NAME[block]} | {label} | {cell(e)} | {cell(a)} | "
                           f"{p4(mw(a, e))}, {cohen_d(a, e):+.2f}, {p4(fisher(a, e))} | {cell(b)} | "
                           f"{p4(mw(b, e))}, {cohen_d(b, e):+.2f}, {p4(fisher(b, e))} | "
                           + (f"{h['A']:.4f} | {h['B']:.4f} |" if h else " | |"))
    published = [r["best"] for r in ecpg_scores[ENV]]
    out += ["", "The planned tests of the comparison use the published ECPG scores, which exist without the step "
            "only. With them, on the evaluation seeds:", "",
            "| Budget | MLES programs | Holm A | Holm B |", "|---|---|--:|--:|"]
    for budget in BUDGETS:
        for label, mode in (("with the step (the planned tests)", WITH), ("without the step", WITHOUT)):
            h = planned(budget, m(budget, "A", "evaluation", mode), m(budget, "B", "evaluation", mode), published, "best")
            out.append(f"| {budget} | {label} | {h['A']:.4f} | {h['B']:.4f} |")
    out.append("")

    # ------------------------------------------------------------------ 4
    out += ["## 4. Counting the reward of the step, or not", "",
            "The MLES runs counted the reward of the no-op step; the authors' task does not. Same episodes, the two "
            "ways of counting, against the published ECPG scores on the evaluation seeds:", "",
            "| Budget | Counting | Mean of the run scores, A | Mean of the run scores, B | Holm A | Holm B |", "|---|---|--:|--:|--:|--:|"]
    for budget in BUDGETS:
        for label, drop in (("reward counted (as run)", False), ("reward left out (authors' task)", True)):
            def counted(cond):
                return [score([x - (f if drop else 0.0) for x, f in zip(e["evaluation"][WITH], e["evaluation"]["reward_of_step"])])
                        for e in mles[(budget, cond)]]
            a, b = counted("A"), counted("B")
            h = planned(budget, a, b, published, "best")
            out.append(f"| {budget} | {label} | {np.mean(a):.2f} | {np.mean(b):.2f} | {h['A']:.4f} | {h['B']:.4f} |")
    out.append("")

    # ------------------------------------------------------------------ 5
    out += ["## 5. Condition B against condition A on the held-out seeds", "",
            "| Budget | Evaluator | A, runs at the success level | B, runs at the success level | Fisher p | Mann-Whitney p on the run scores |",
            "|---|---|--:|--:|--:|--:|"]
    for budget in BUDGETS:
        for label, mode in (("with the step (as run)", WITH), ("without the step", WITHOUT)):
            a, b = m(budget, "A", "heldout", mode), m(budget, "B", "heldout", mode)
            out.append(f"| {budget} | {label} | {wins(a)} of 10 | {wins(b)} of 10 | {p3(fisher(a, b))} | {p3(mw(a, b))} |")
    a, b = m("matched", "A", "evaluation", WITH), m("matched", "B", "evaluation", WITH)
    out += ["", f"On the evaluation seeds, as run, matched budget: Mann-Whitney p = {mw(a, b):.3f} between the two conditions.", ""]

    # ------------------------------------------------------------------ 6
    programs = sample["programs"]
    out += ["## 6. A random sample of the programs the MLES runs evaluated", "",
            f"{sample['programs_per_run']} programs per run, drawn without regard to their score among the distinct programs "
            f"with a score in the first {sample['record_cap']} evaluation records ({len(programs)} programs; generator "
            f"seed {sample['generator_seed']}). Largest difference between the returns with the step on the evaluation "
            f"seeds and the returns the runs stored: {sample['largest_difference_from_stored_returns']:g}. "
            "Change = without the step minus with it.", "",
            "| Seeds | Condition | Programs | Mean change of the score | Programs lower / higher / same | Wilcoxon p | Mean change of the mean return | Wilcoxon p |",
            "|---|---|--:|--:|--:|--:|--:|--:|"]
    for block in BLOCK_NAME:
        for conds, label in (("A", "A"), ("B", "B"), ("AB", "A and B")):
            rows = [p for p in programs if p["condition"] in conds]
            a = np.array([score(p[block][WITH]) for p in rows]); b = np.array([score(p[block][WITHOUT]) for p in rows])
            ma = np.array([np.mean(p[block][WITH]) for p in rows]); mb = np.array([np.mean(p[block][WITHOUT]) for p in rows])
            out.append(f"| {BLOCK_NAME[block]} | {label} | {len(rows)} | {(b - a).mean():+.2f} | {signs(a, b)} | {p4(paired(a, b))} | "
                       f"{(mb - ma).mean():+.2f} | {p4(paired(ma, mb))} |")
    out += ["", "## What is not measured", "",
            "Each search ran under its own evaluator. Whether the step changes what a search finds would need new "
            "runs. The numbers above are for the programs the runs produced.", ""]

    target = ROOT / "stats" / "noop_step.md"
    target.write_text("\n".join(out).rstrip("\n") + "\n")
    print(f"Written: {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
