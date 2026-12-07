#!/usr/bin/env python3
"""ECPG against the LangProp-like baseline: every number of the comparison, from the files under data/.

Reads   data/langprop_runs/*.json     the state file of each baseline run (checkpoints/experiment_state.json of
                                      its run folder, unchanged), named after the folder:
                                      <environment>_langprop_run<NN>_<start time>.json
        data/langprop_job_logs.csv    per run, the counts read from its job log (calls that failed, rewrites
                                      that were not valid); the logs themselves are not in the repository
        data/results_30runs.json      the ECPG and PPO series, 30 runs each
Writes  data/langprop_comparison.md and data/langprop_results.json

  python3 src/analyze_langprop.py

Which runs count. The rule is the one of the analysis that made the numbers of the thesis: a folder whose name
starts with "_" or holds "_run99_" (the smoke test) is left out; of the folders of one environment and run
number, those whose state file has generation >= 199 (the last of the 200 refinement steps) and a numeric best
score are complete; the last complete one in name order counts. data/langprop_runs/ holds the 90 state files
that count (data/README.md says what else was in the run directory), so the rule keeps all of them.

Score of a run: best_reward_ever, the best median return of 21 seeded episodes that the run reached.
History of a run: one entry per initial policy that could be scored and per refinement step that returned code
(a rewrite that is not valid repeats the score of its parent; a step whose LLM call failed leaves no entry).
Statistics: Mann-Whitney U, two-sided; Cohen's d with the pooled standard deviation (positive = ECPG higher);
95% interval of a mean with Student's t, df = n - 1. Hours of a run: from the start time in the folder name to
the time written in the state file. Needs numpy and scipy.
"""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RUNS_DIR = DATA_DIR / "langprop_runs"
ENVS = ("Pendulum-v1", "Swimmer-v5", "HalfCheetah-v5")
COMPLETE_GENERATION = 199
NAME = re.compile(r"^(?P<env>.+?)_langprop_run(?P<run>\d+)_(?P<start>\d{8}_\d{6})$")
LEVELS = {"Pendulum-v1": -150.0, "Swimmer-v5": 150.0}     # the two score levels the text uses


def describe(values) -> dict:
    v = np.asarray(values, float)
    n = len(v)
    sd = float(v.std(ddof=1))
    return {"n": n, "mean": float(v.mean()), "std": sd, "ci95": float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)),
            "min": float(v.min()), "max": float(v.max()), "values": [float(x) for x in v]}


def cohen_d(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled)


def effect_label(d: float) -> str:
    d = abs(d)
    return "negligible" if d < 0.2 else "small" if d < 0.5 else "medium" if d < 0.8 else "large"


def load_runs() -> dict:
    """The runs that count, per environment, in run order."""
    by_run = {env: {} for env in ENVS}
    for path in sorted(RUNS_DIR.glob("*.json")):
        name = path.stem
        match = NAME.match(name)
        if name.startswith("_") or "_run99_" in name or not match or match.group("env") not in by_run:
            continue
        state = json.loads(path.read_text())
        history = [g[0]["reward"] for g in state.get("all_generations", []) if isinstance(g, list) and g and "reward" in g[0]]
        best, last = -float("inf"), 0
        for index, reward in enumerate(history):
            if isinstance(reward, (int, float)) and reward > best:
                best, last = reward, index
        start = datetime.strptime(match.group("start"), "%Y%m%d_%H%M%S")
        end = datetime.strptime(state["timestamp"], "%Y-%m-%d %H:%M:%S")
        by_run[match.group("env")].setdefault(int(match.group("run")), []).append({
            "file": path.name, "run": int(match.group("run")), "generation": state.get("generation"),
            "best": state.get("best_reward_ever"), "history": history, "last_improvement": last,
            "initial": sum(1 for g in state.get("all_generations", []) if str(g[0].get("step", "")).startswith("init_")),
            "hours": (end - start).total_seconds() / 3600, "config": state.get("langprop_config", {})})
    chosen = {}
    for env in ENVS:
        chosen[env] = []
        for run in sorted(by_run[env]):
            complete = [r for r in by_run[env][run] if isinstance(r["generation"], int) and r["generation"] >= COMPLETE_GENERATION
                        and isinstance(r["best"], (int, float))]
            if not complete:
                raise SystemExit(f"{env} run {run}: no complete state file")
            chosen[env].append(complete[-1])
        if [r["run"] for r in chosen[env]] != list(range(1, 31)):
            raise SystemExit(f"{env}: the runs that count are not runs 1 to 30")
    return chosen


def load_job_logs() -> dict:
    with open(DATA_DIR / "langprop_job_logs.csv") as handle:
        return {row["state_file"]: {k: (int(v) if v.isdigit() else v) for k, v in row.items()} for row in csv.DictReader(handle)}


def main() -> None:
    runs = load_runs()
    logs = load_job_logs()
    series = json.loads((DATA_DIR / "results_30runs.json").read_text())
    configs = {json.dumps(r["config"], sort_keys=True) for env in ENVS for r in runs[env]}
    assert len(configs) == 1, configs
    config = json.loads(configs.pop())
    budget = config["n_initial"] + config["n_steps"]

    md = ["# ECPG against the LangProp-like baseline", "",
          "Built by `src/analyze_langprop.py` from `data/langprop_runs/` (the state file of each of the 90 baseline runs), "
          "`data/langprop_job_logs.csv` and `data/results_30runs.json`. Do not edit by hand.", "",
          "**Score of a run:** the best median return of 21 seeded episodes that the run reached (`best_reward_ever`), with the same "
          "executor and the same seeds for every method.", "",
          f"**Budget of the baseline:** {config['n_initial']} initial policies and {config['n_steps']} sequential refinement steps, "
          f"{budget} LLM calls per run, a bank of {config['bank_size']} policies, no video and no vision model. ECPG: 30 generations, "
          "population 21, up to 3 versions per individual. 30 runs per method and environment.", "",
          "**Statistics:** Mann-Whitney U, two-sided; Cohen's d with the pooled standard deviation (positive: ECPG higher); "
          "95% interval of a mean with Student's t.", ""]
    results = {}
    for env in ENVS:
        rows = runs[env]
        lp = [r["best"] for r in rows]
        prop, pod, ppo = (series["extended"][env]["prop"]["values"], series["extended"][env]["pod_rep"]["values"],
                          series["ppo"][env]["values"])
        s_lp, s_prop, s_pod, s_ppo = map(describe, (lp, prop, pod, ppo))
        tests = {}
        for key, other in (("prop_vs_langprop", prop), ("pod_rep_vs_langprop", pod)):
            u, p = stats.mannwhitneyu(other, lp, alternative="two-sided")
            d = cohen_d(other, lp)
            tests[key] = {"U": float(u), "p": float(p), "cohen_d": d, "effect": effect_label(d)}
        plateau = [(r["last_improvement"], len(r["history"])) for r in rows]
        hours = [r["hours"] for r in rows]
        counts = [logs[r["file"]] for r in rows]
        assert all(len(r["history"]) == c["initial_policies_scored"] + c["refinements_scored"] + c["refinements_invalid"]
                   and r["initial"] == c["initial_policies_scored"] for r, c in zip(rows, counts)), env
        results[env] = {
            "langprop": s_lp,
            "ecpg_prop": {k: s_prop[k] for k in ("n", "mean", "std", "ci95", "min", "max")},
            "ecpg_pod_rep": {k: s_pod[k] for k in ("n", "mean", "std", "ci95", "min", "max")},
            "ppo": {k: s_ppo[k] for k in ("n", "mean", "std", "ci95", "min", "max")},
            "tests": tests,
            "plateau": {"mean_last_improvement_step": float(np.mean([p[0] for p in plateau])),
                        "mean_total_steps": float(np.mean([p[1] for p in plateau])),
                        "per_run": [{"last_improvement": a, "total": b} for a, b in plateau]},
            "calls": {"budget_per_run": budget,
                      "history_entries_min": min(p[1] for p in plateau), "history_entries_max": max(p[1] for p in plateau),
                      "initial_policies_invalid": sum(c["initial_policies_invalid"] for c in counts),
                      "refinements_scored": sum(c["refinements_scored"] for c in counts),
                      "refinements_invalid": sum(c["refinements_invalid"] for c in counts),
                      "refinements_llm_call_failed": sum(c["refinements_llm_call_failed"] for c in counts),
                      "runs_with_a_failed_call": sum(c["refinements_llm_call_failed"] > 0 for c in counts)},
            "hours": {"median": float(np.median(hours)), "mean": float(np.mean(hours)), "min": min(hours), "max": max(hours),
                      "sum": float(np.sum(hours)), "per_run": [round(h, 4) for h in hours]},
        }

        md += [f"## {env}", "",
               "| Method | Runs | Mean | Standard deviation | 95% interval | Lowest | Highest |", "|---|--:|--:|--:|--:|--:|--:|"]
        for label, s in (("LangProp-like baseline", s_lp), ("ECPG prop", s_prop), ("ECPG pod_rep", s_pod), ("PPO", s_ppo)):
            md.append(f"| {label} | {s['n']} | {s['mean']:.2f} | {s['std']:.2f} | ±{s['ci95']:.2f} | {s['min']:.2f} | {s['max']:.2f} |")
        md += ["", "| Comparison | Mann-Whitney U | p | Cohen's d | Effect |", "|---|--:|--:|--:|---|"]
        for label, key in (("ECPG prop against the baseline", "prop_vs_langprop"), ("ECPG pod_rep against the baseline", "pod_rep_vs_langprop")):
            t = tests[key]
            md.append(f"| {label} | {t['U']:.1f} | {t['p']:.2e} | {t['cohen_d']:.3f} | {t['effect']} |")
        md.append("")
        if env in LEVELS:
            level = LEVELS[env]
            above = {"langprop": sum(v > level for v in lp), "ecpg_prop": sum(v > level for v in prop), "ecpg_pod_rep": sum(v > level for v in pod)}
            results[env]["runs_above_level"] = {"level": level, **above}
            md += [f"Runs with a score above {level:g}: baseline {above['langprop']} of 30, ECPG prop {above['ecpg_prop']} of 30, "
                   f"ECPG pod_rep {above['ecpg_pod_rep']} of 30.", ""]
        if env == "Pendulum-v1":
            common = max(set(round(v, 2) for v in lp), key=lambda x: sum(round(v, 2) == x for v in lp))
            same = [r for r in rows if round(r["best"], 2) == common]
            results[env]["success_rate"] = {"langprop": sum(v > -150 for v in lp), "ecpg_prop": sum(v > -150 for v in prop),
                                            "identical_953": len(same)}
            earliest = min(same, key=lambda r: r["last_improvement"])
            md += [f"Most frequent score of the baseline: {common:.2f}, in {len(same)} runs (runs {', '.join(str(r['run']) for r in same)}). "
                   f"Run {earliest['run']} reached it at entry {earliest['last_improvement'] + 1} of its history (refinement step "
                   f"{earliest['last_improvement'] + 1 - earliest['initial']}) and none of its remaining "
                   f"{len(earliest['history']) - 1 - earliest['last_improvement']} entries is higher.", ""]
        c = results[env]["calls"]
        md += [f"**Plateau.** Position of the last improvement in the history of a run, counted from 0: mean "
               f"{results[env]['plateau']['mean_last_improvement_step']:.1f}; mean length of the history "
               f"{results[env]['plateau']['mean_total_steps']:.1f} entries (from {c['history_entries_min']} to {c['history_entries_max']}).",
               "",
               "Per run, last improvement / entries: " + ", ".join(f"{a}/{b}" for a, b in plateau), "",
               f"**Calls.** Of the {30 * config['n_initial']} initial policies, {c['initial_policies_invalid']} could not be scored. Of the "
               f"{30 * config['n_steps']:,} refinement steps, {c['refinements_scored']:,} returned a policy that was scored, "
               f"{c['refinements_invalid']} a rewrite that was not valid, and in {c['refinements_llm_call_failed']} the LLM call failed "
               f"({c['runs_with_a_failed_call']} runs have at least one such step).", "",
               f"**Hours per run** (one GPU per run): median {results[env]['hours']['median']:.2f}, from {min(hours):.2f} to {max(hours):.2f}, "
               f"sum of the 30 runs {sum(hours):.1f}.", ""]

    medians = [results[env]["hours"]["median"] for env in ENVS]
    total = sum(results[env]["hours"]["sum"] for env in ENVS)
    md += ["## All three environments", "",
           f"Hours of the 90 runs: {total:.1f} in sum, from {min(results[e]['hours']['min'] for e in ENVS):.2f} to "
           f"{max(results[e]['hours']['max'] for e in ENVS):.2f} per run. Medians per environment: "
           + ", ".join(f"{m:.2f}" for m in medians) + f"; 30 runs at the median of each environment: {30 * sum(medians):.1f} hours.", "",
           f"Calls: {sum(results[e]['calls']['refinements_llm_call_failed'] for e in ENVS)} refinement steps with a failed LLM call, "
           f"{sum(results[e]['calls']['refinements_invalid'] for e in ENVS)} rewrites that were not valid, "
           f"{sum(results[e]['calls']['initial_policies_invalid'] for e in ENVS)} initial policies that could not be scored; "
           f"{sum(results[e]['calls']['runs_with_a_failed_call'] for e in ENVS)} of the 90 runs have at least one failed call.", ""]
    (DATA_DIR / "langprop_comparison.md").write_text("\n".join(md))
    (DATA_DIR / "langprop_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n".join(md))
    print("written: data/langprop_comparison.md and data/langprop_results.json")


if __name__ == "__main__":
    main()
