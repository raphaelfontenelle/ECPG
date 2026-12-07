#!/usr/bin/env python3
"""Build every number of the ECPG-MLES comparison from the files under results/.

Reads   results/analysis/heldout_*.json        MLES, best program of each run on both seed blocks
        results/analysis/heldout_cap_*.json    the same at the matched budget
        results/analysis/ecpg_heldout_*.json   ECPG prop, published best and re-evaluation on both blocks
        results/mles_runs.csv                  cost of each run, and a cross-check of the scores
Writes  stats/tables.md and stats/tables.json

  python3 stats/build_tables.py

Conventions. Score of a run: the best median return over the 21 evaluation seeds (42 to 62) that
the run reached. Held-out score: the median return of that best program on seeds 100 to 120.
Success level: at least 200 for LunarLander-v3, above -150 for Pendulum-v1. Tests: Mann-Whitney U,
two-sided, each MLES condition against ECPG prop; Holm correction over the four planned tests;
Fisher exact test on the runs at the success level; Cohen's d with the pooled standard deviation
(positive = MLES higher); confidence intervals of a mean with Student's t; Wilcoxon signed-rank test
for paired scores, computed by wilcoxon_p below so that every SciPy version gives the same number.
Needs numpy and scipy; stats/requirements.txt names the versions that built the files of the repository.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ENVS = ("LunarLander-v3", "Pendulum-v1")
CONDITIONS = {"A": "MLES A (text)", "B": "MLES B (full)"}
SUCCESS = {"LunarLander-v3": (lambda v: v >= 200, "200 or more"), "Pendulum-v1": (lambda v: v > -150, "above -150")}


def newest(pattern: str, accept) -> tuple:
    for path in sorted((RESULTS / "analysis").glob(pattern), reverse=True):
        doc = json.loads(path.read_text())
        if accept(doc):
            return path.name, doc
    raise SystemExit(f"no analysis file matches {pattern}")


def load() -> tuple:
    files = {}
    files["full"], full = newest("heldout_2*.json", lambda d: not d.get("list_only") and not d.get("record_caps"))
    files["matched"], capped = newest("heldout_cap_*.json", lambda d: not d.get("list_only") and d.get("record_caps"))
    files["ecpg"], ecpg_doc = newest("ecpg_heldout_*.json", lambda d: bool(d.get("runs")))
    mles = {}
    for budget, doc in (("full", full), ("matched", capped)):
        for entry in doc["runs"]:
            if not entry.get("counted"):
                continue
            mles.setdefault((budget, entry["cond"], entry["env"]), []).append({
                "run": entry["run"], "folder": entry["counted"]["folder"], "best": entry["counted"]["best"],
                "at": entry["counted"]["best_position"], "solved": entry["evaluation_block"]["success"],
                "held": entry["heldout"]["median"], "held_mean": entry["heldout"]["mean"], "held_min": entry["heldout"]["min"],
                "held_solved": entry["heldout"]["success"],
                "reproduction": entry.get("reproduction_max_abs_difference")})
    for rows in mles.values():
        rows.sort(key=lambda r: r["run"])
    ecpg = {env: sorted(({"run": e["run"], "folder": e["folder"], "best": e["published"], "rerun": e["evaluation_block"]["median"],
                          "solved": e["evaluation_block"]["success"], "held": e["heldout"]["median"],
                          "held_solved": e["heldout"]["success"]} for e in ecpg_doc["runs"] if e["env"] == env),
                        key=lambda r: r["run"]) for env in ENVS}
    cost = {}
    with open(RESULTS / "mles_runs.csv") as handle:
        for row in csv.DictReader(handle):
            if row["counted"] == "yes":
                cost.setdefault((row["condition"], row["environment"]), []).append(row)
    caps = capped["record_caps"]
    # cross-checks: the three sources must tell the same story
    for (budget, cond, env), rows in mles.items():
        table = {int(r["run"]): r for r in cost[(cond, env)]}
        column = "best_median" if budget == "full" else "best_median_within_cap"
        assert len(rows) == len(table) == 10, (budget, cond, env, len(rows))
        assert all(abs(r["best"] - float(table[r["run"]][column])) < 1e-9 and r["folder"] == table[r["run"]]["folder"] for r in rows), (budget, cond, env)
        assert all(r["reproduction"] is not None and r["reproduction"] <= 1e-9 for r in rows), (budget, cond, env)
    assert all(len(ecpg[env]) == 30 for env in ENVS)
    return mles, ecpg, cost, caps, files


def describe(values, ok) -> dict:
    a = np.asarray(values, float)
    n = len(a)
    sd = a.std(ddof=1)
    return {"n": n, "mean": a.mean(), "ci95": stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n), "sd": sd, "median": float(np.median(a)),
            "min": a.min(), "max": a.max(), "success": int(sum(bool(ok(v)) for v in a))}


def cohen_d(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled)


def compare(a, b, ok) -> dict:
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    ka, kb = sum(bool(ok(v)) for v in a), sum(bool(ok(v)) for v in b)
    return {"U": float(u), "p": float(p), "d": cohen_d(a, b), "success_a": ka, "success_b": kb,
            "fisher_p": float(stats.fisher_exact([[ka, len(a) - ka], [kb, len(b) - kb]])[1])}


def welch(a, b) -> tuple:
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    half = stats.t.ppf(0.975, df) * np.sqrt(va + vb)
    diff = a.mean() - b.mean()
    return float(diff), float(diff - half), float(diff + half)


def shift(a, b) -> tuple:
    """Hodges-Lehmann shift (median of the pairwise differences), bootstrap 95% interval, seed 42."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(42)
    boot = [np.median(np.subtract.outer(rng.choice(a, len(a)), rng.choice(b, len(b)))) for _ in range(5000)]
    return float(np.median(np.subtract.outer(a, b))), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def wilcoxon_p(a, b) -> float:
    """Two-sided p-value of the Wilcoxon signed-rank test for paired scores.

    The pairs with a difference of zero are dropped (Wilcoxon's rule); the other differences are ranked by
    absolute value, tied values share the mean of their ranks; the statistic is the sum of the ranks of the
    positive differences. The p-value is twice the smaller tail, at most 1.

      exact      when no difference is zero and no two are tied (up to 50 pairs), and, with zeros or ties,
                 when there are at most 13 pairs: the null distribution is that of the statistic over all
                 assignments of signs to the observed ranks;
      normal     otherwise: normal approximation with the correction of the variance for ties and without
                 continuity correction.

    This is what scipy.stats.wilcoxon(a, b) does by default in SciPy 1.18.1, the version that built the
    files of the repository. Older versions (1.13.1 was tried) use the normal approximation whenever a
    difference is zero, which gives other numbers for groups of 10 runs; this function does not depend on
    the version. It returns nan when every difference is zero.
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    pairs = len(d)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return float("nan")
    ranks = stats.rankdata(np.abs(d))
    statistic = float(ranks[d > 0].sum())
    tied = len(set(ranks.tolist())) < n
    if (not tied and n == pairs and pairs <= 50) or ((tied or n < pairs) and pairs <= 13):
        doubled = [int(round(2 * r)) for r in ranks]          # ranks are multiples of one half
        counts = [1] + [0] * sum(doubled)                     # counts[s]: sign assignments with rank sum s / 2
        for r in doubled:
            for s in range(len(counts) - 1, r - 1, -1):
                counts[s] += counts[s - r]
        at = int(round(2 * statistic))
        total = 2 ** n
        lower, upper = sum(counts[:at + 1]) / total, sum(counts[at:]) / total
        return float(min(1.0, 2 * min(lower, upper)))
    _, sizes = np.unique(ranks, return_counts=True)
    mean = n * (n + 1) / 4
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - float((sizes ** 3 - sizes).sum()) / 48)
    return float(math.erfc(abs(statistic - mean) / sd / math.sqrt(2)))


def holm(pvalues: dict) -> dict:
    out, running = {}, 0.0
    for i, key in enumerate(sorted(pvalues, key=pvalues.get)):
        running = min(1.0, max(running, (len(pvalues) - i) * pvalues[key]))
        out[key] = running
    return out


def power(d: float, n1: int, n2: int, alpha: float = 0.05) -> float:
    df, nc = n1 + n2 - 2, d * np.sqrt(n1 * n2 / (n1 + n2))
    critical = stats.t.ppf(1 - alpha / 2, df)
    return float(1 - stats.nct.cdf(critical, df, nc) + stats.nct.cdf(-critical, df, nc))


def f(value, digits=2, sign=False) -> str:
    return f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"


def main() -> None:
    mles, ecpg, cost, caps, files = load()
    out = {"sources": files, "record_caps": caps, "budgets": {}}
    md = ["# ECPG and MLES: tables", "",
          "Generated by `stats/build_tables.py` from the files under `results/`. Do not edit by hand.", "",
          f"Sources: `{files['full']}` (full budget), `{files['matched']}` (matched budget), `{files['ecpg']}` (ECPG prop).", "",
          "Success level: LunarLander-v3 200 or more, Pendulum-v1 above -150. MLES against ECPG prop: Mann-Whitney U, two-sided; "
          "d = Cohen's d with pooled SD, positive when MLES is higher; Fisher exact test on the runs at the success level.", ""]

    md += ["## 1. Runs and cost", "",
           "| Condition | Environment | Runs | Evaluation records per run | LLM calls per run | Failed calls | Hours per run | Total hours |",
           "|---|---|--:|--:|--:|--:|--:|--:|"]
    total_hours = 0.0
    for cond in CONDITIONS:
        for env in ENVS:
            rows = cost[(cond, env)]
            calls, hours, records = [int(r["llm_calls"]) for r in rows], [float(r["hours"]) for r in rows], [int(r["records"]) for r in rows]
            total_hours += sum(hours)
            md.append(f"| {cond} | {env} | {len(rows)} | {min(records)} to {max(records)} | {min(calls)} to {max(calls)} (mean {np.mean(calls):.0f}) | "
                      f"{sum(int(r['llm_failures']) for r in rows)} | {min(hours):.2f} to {max(hours):.2f} | {sum(hours):.1f} |")
            out.setdefault("cost", {})[f"{cond}|{env}"] = {"calls_mean": float(np.mean(calls)), "hours_total": float(sum(hours)),
                                                           "failed_calls": sum(int(r["llm_failures"]) for r in rows)}
    md += ["", f"Total: {total_hours:.1f} GPU-hours for the 40 counted runs.", ""]
    out["cost"]["total_hours"] = total_hours

    section = 2
    for budget, title in (("matched", "Matched budget"), ("full", "Full budget")):
        note = ("best program among the first " + " / ".join(f"{caps[e]:,}" for e in ENVS) + " evaluation records "
                "(LunarLander-v3 / Pendulum-v1), the mean number of code versions an ECPG run generated"
                if budget == "matched" else "best program of the whole run (720 / 1,890 samples)")
        md += [f"## {section}. {title}: {note}", ""]
        section += 1
        result = out["budgets"][budget] = {}
        planned = {}
        for env in ENVS:
            ok, label = SUCCESS[env]
            e_best, e_held = [r["best"] for r in ecpg[env]], [r["held"] for r in ecpg[env]]
            md += [f"### {env} (success level: {label})", "",
                   "| Group | n | Seeds | Mean ± CI95 | SD | Median | Min | Max | Runs at success level | U | p | d | Fisher p |",
                   "|---|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
            groups = [("ECPG prop", e_best, e_held, sum(r["solved"] for r in ecpg[env]), sum(r["held_solved"] for r in ecpg[env]))]
            for cond, name in CONDITIONS.items():
                rows = mles[(budget, cond, env)]
                groups.append((name, [r["best"] for r in rows], [r["held"] for r in rows], sum(r["solved"] for r in rows), sum(r["held_solved"] for r in rows)))
            for name, best, held, solved, held_solved in groups:
                for seeds, values, reference in (("42+e", best, e_best), ("100+e", held, e_held)):
                    s = describe(values, ok)
                    cells = ["", "", "", ""]
                    key = f"{env}|{name}|{seeds}"
                    result[key] = {k: float(v) for k, v in s.items()}
                    if name != "ECPG prop":
                        c = compare(values, reference, ok)
                        result[key].update(c)
                        result[key]["welch"] = welch(values, reference)
                        result[key]["shift"] = shift(values, reference)
                        cells = [f(c["U"], 1), f(c["p"], 4), f(c["d"], 2, True), f(c["fisher_p"], 4)]
                        if seeds == "42+e":
                            planned[(name, env)] = c["p"]
                    md.append(f"| {name} | {s['n']} | {seeds} | {f(s['mean'])} ± {f(s['ci95'])} | {f(s['sd'])} | {f(s['median'])} | {f(s['min'])} | {f(s['max'])} | "
                              f"{s['success']}/{s['n']} | " + " | ".join(cells) + " |")
                result[f"{env}|{name}|episodes"] = {"solved_42": int(solved), "solved_100": int(held_solved), "episodes": 21 * len(best)}
            md += ["", "Episodes at the success level, seeds 42+e → 100+e: "
                   + "; ".join(f"{name} {solved}/{21 * len(best)} → {held_solved}/{21 * len(best)}" for name, best, _, solved, held_solved in groups) + ".", ""]
            a, b = mles[(budget, "A", env)], mles[(budget, "B", env)]
            ab = {seeds: compare([r[k] for r in a], [r[k] for r in b], ok) for seeds, k in (("42+e", "best"), ("100+e", "held"))}
            result[f"{env}|A vs B"] = ab
            md += ["A against B: " + "; ".join(f"seeds {s}: U = {f(c['U'], 1)}, p = {f(c['p'], 4)}, d = {f(c['d'], 2, True)} (positive = A higher), "
                                               f"runs at success level {c['success_a']}/10 against {c['success_b']}/10 (Fisher p = {f(c['fisher_p'], 4)})"
                                               for s, c in ab.items()) + ".", ""]
            if env == "Pendulum-v1":
                good = [r for r in ecpg[env] if ok(r["best"])]
                line = [f"ECPG {sum(r['held'] >= -250 for r in ecpg[env])}/30 (among its {len(good)} runs at the success level on 42+e: {sum(r['held'] >= -250 for r in good)}/{len(good)})"]
                for cond, name in CONDITIONS.items():
                    line.append(f"{name} {sum(r['held'] >= -250 for r in mles[(budget, cond, env)])}/10")
                md += ["Held-out median at -250 or better: " + "; ".join(line) + ".", ""]
        adjusted = holm(planned)
        result["holm"] = {f"{name}|{env}": {"p": planned[(name, env)], "holm": adjusted[(name, env)]} for name, env in planned}
        md += ["### Holm correction over the four planned tests (seeds 42+e)", "", "| Test | Raw p | Holm p |", "|---|--:|--:|"]
        md += [f"| {name}, {env} | {f(planned[(name, env)], 4)} | {f(adjusted[(name, env)], 4)} |" for name, env in sorted(planned, key=planned.get)]
        md += ["", "### Size of each difference, MLES minus ECPG prop", "",
               "| Environment | Condition | Seeds | Difference in means [95% CI, Welch] | Typical shift [95% interval] |", "|---|---|---|--:|--:|"]
        for env in ENVS:
            for name in CONDITIONS.values():
                for seeds in ("42+e", "100+e"):
                    w, h = result[f"{env}|{name}|{seeds}"]["welch"], result[f"{env}|{name}|{seeds}"]["shift"]
                    md.append(f"| {env} | {name} | {seeds} | {f(w[0], 2, True)} [{f(w[1], 2, True)}, {f(w[2], 2, True)}] | {f(h[0], 2, True)} [{f(h[1], 2, True)}, {f(h[2], 2, True)}] |")
        md += ["", "Typical shift: median of the pairwise differences (Hodges-Lehmann), bootstrap interval with 5,000 resamples and seed 42. "
               "The planned test is the Mann-Whitney test; these intervals are descriptive.", ""]

    md += [f"## {section}. Drop from the evaluation seeds to the held-out seeds (full budget)", "",
           "| Group | Environment | Mean on 42+e | Mean on 100+e | Mean drop | Wilcoxon signed-rank p |", "|---|---|--:|--:|--:|--:|"]
    drops = out["drops"] = {}
    for env in ENVS:
        series = [("ECPG prop (rerun)", [r["rerun"] for r in ecpg[env]], [r["held"] for r in ecpg[env]])]
        series += [(name, [r["best"] for r in mles[("full", cond, env)]], [r["held"] for r in mles[("full", cond, env)]]) for cond, name in CONDITIONS.items()]
        for name, best, held in series:
            p = wilcoxon_p(best, held)
            drops[f"{env}|{name}"] = {"mean_42": float(np.mean(best)), "mean_100": float(np.mean(held)), "drop": float(np.mean(best) - np.mean(held)), "p": p}
            md.append(f"| {name} | {env} | {f(np.mean(best))} | {f(np.mean(held))} | {f(np.mean(best) - np.mean(held))} | {p:.2g} |")
    md += ["", "For ECPG the 42+e column is the re-evaluation of the best policy of each run, not the published value.", ""]
    section += 1

    md += [f"## {section}. What the sample sizes can detect", "",
           "Two-sided test at 0.05, t-test approximation.", "",
           "| Runs | Smallest d detected with 80% power | Power at d = 0.5 | at d = 0.8 | at d = 1.0 |", "|---|--:|--:|--:|--:|"]
    out["power"] = {}
    for n1, n2 in ((10, 30), (20, 30), (30, 30)):
        smallest = optimize.brentq(lambda d: power(d, n1, n2) - 0.8, 0.1, 3)
        out["power"][f"{n1}v{n2}"] = {"d80": smallest, "0.5": power(0.5, n1, n2), "0.8": power(0.8, n1, n2), "1.0": power(1.0, n1, n2)}
        md.append(f"| {n1} against {n2} | {f(smallest)} | {f(power(0.5, n1, n2))} | {f(power(0.8, n1, n2))} | {f(power(1.0, n1, n2))} |")
    md.append("")

    (ROOT / "stats" / "tables.md").write_text("\n".join(md))
    (ROOT / "stats" / "tables.json").write_text(json.dumps(out, indent=1))
    print(f"written: stats/tables.md ({len(md)} lines) and stats/tables.json")


if __name__ == "__main__":
    main()
