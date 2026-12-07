#!/usr/bin/env python3
"""Build the tables of the checks made after the results pack, from the files under checks/.

Reads   checks/thought_rule_rates_*.json      the stored answers of the 40 counted runs, sorted by the
                                              form of their {thought} (thought_rule_rates.py)
        checks/heuristic_noop_check_*.json    the heuristic controller of the authors' moon-lander
                                              template, with and without the no-op step
                                              (heuristic_noop_check.py)
        checks/ecpg_published_cost_*.json     hours and LLM calls of the 780 published ECPG runs
                                              (ecpg_published_cost.py)
        checks/reacher_draws_*.json           the random term of the best Reacher-v5 policy
                                              (ecpg_checks/reacher_draws.py)
        checks/pendulum_benchmark_*.json      the best Pendulum-v1 policy against a dynamic-programming
                                              benchmark (ecpg_checks/pendulum_benchmark.py)
        checks/best_policies_*.json           the five best policies under two MuJoCo versions
                                              (ecpg_checks/best_policies.py)
Writes  stats/checks.md

  python3 stats/build_checks.py

The newest file of each kind is used. Python standard library only.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT / "checks"
GROUPS = ("A/LunarLander-v3", "A/Pendulum-v1", "B/LunarLander-v3", "B/Pendulum-v1")
KINDS = ("one line", "several lines", "no braces", "no function", "no answer")
ORIGINS = ("several lines only", "one line", "both kinds", "not found among the answers")
SUCCESS_LEVEL = 200.0
WITH_STEP = "campaign evaluator (has the no-op step)"
COPY_WITH = "copy of its loop, with the no-op step"
COPY_WITHOUT = "copy of its loop, without the no-op step"


def newest(pattern: str) -> Path:
    found = sorted(CHECKS.glob(pattern))
    if not found:
        raise SystemExit(f"No file {pattern} under {CHECKS}")
    return found[-1]


def share(part: int, whole: int) -> str:
    return f"{part:,} ({100 * part / whole:.1f}%)" if whole else f"{part:,}"


def group_name(key: str) -> str:
    condition, environment = key.split("/")
    return f"{condition}, {environment}"


def thought_tables(path: Path) -> list:
    doc = json.loads(path.read_text())
    groups, runs = doc["groups"], doc["runs"]
    missing = [g for g in GROUPS if g not in groups]
    if missing:
        raise SystemExit(f"{path.name} lacks the groups {missing}")
    out = ["## 1. Answers whose `{thought}` spans several lines", ""]
    out += [f"Source: `checks/{path.name}` (written {doc['written']}), made by "
            "`overlay/example/mles_ecpg/thought_rule_rates.py` from the stored answers of the counted runs.", ""]
    out += ["MLES as released keeps an answer only when it holds a function and a `{thought}` that opens and closes "
            "on one line; an answer without such a thought is dropped, code included. Every campaign run also "
            "accepted a thought that spans several lines. The table sorts every answer the runs received. "
            "\"Accepted\" is what the campaign rule kept and passed on for evaluation (one line or several lines).", ""]
    out += ["| Group | Runs | Answers received | Accepted | Thought on one line | Thought over several lines "
            "(dropped by MLES as released) | No braces at all (dropped under both rules) | No function | No answer |",
            "|---|--:|--:|--:|--:|--:|--:|--:|--:|"]
    total = {k: 0 for k in KINDS}
    total_runs = 0
    for key in GROUPS:
        g = groups[key]
        kinds, kept = g["kinds"], g["kept"]
        received = sum(kinds[k] for k in KINDS)
        if kept != kinds["one line"] + kinds["several lines"]:
            raise SystemExit(f"{key}: 'kept' is not one line plus several lines")
        out.append(f"| {group_name(key)} | {g['runs']} | {received:,} | {kept:,} | {share(kinds['one line'], kept)} | "
                   f"{share(kinds['several lines'], kept)} | {kinds['no braces']:,} | {kinds['no function']:,} | "
                   f"{kinds['no answer']:,} |")
        total_runs += g["runs"]
        for k in KINDS:
            total[k] += kinds[k]
    kept = total["one line"] + total["several lines"]
    received = sum(total.values())
    out.append(f"| All | {total_runs} | {received:,} | {kept:,} | {share(total['one line'], kept)} | "
               f"{share(total['several lines'], kept)} | {total['no braces']:,} | {total['no function']:,} | "
               f"{total['no answer']:,} |")
    out.append("")
    shares = [r["share_several_lines"] for r in runs if r.get("share_several_lines") is not None]
    out += [f"Percentages are shares of the accepted answers. Of all {received:,} answers received, "
            f"{100 * total['one line'] / received:.1f}% have a one-line thought and {100 * kept / received:.1f}% "
            f"were accepted by the campaign rule. Per run, the share of several-line answers among the accepted "
            f"ones goes from {100 * min(shares):.1f}% to {100 * max(shares):.1f}% ({len(shares)} runs).", ""]

    out += ["### By operator: one line / several lines / no braces", ""]
    operators = []
    for key in GROUPS:
        for op in groups[key]["by_operator"]:
            if op not in operators:
                operators.append(op)
    operators.sort(key=lambda op: (op != "Initialization", op))
    out += ["| Operator | " + " | ".join(group_name(k) for k in GROUPS) + " |", "|---|" + "--:|" * len(GROUPS)]
    for op in operators:
        cells = []
        for key in GROUPS:
            c = groups[key]["by_operator"].get(op)
            cells.append("" if c is None else f"{c['one line']:,} / {c['several lines']:,} / {c['no braces']:,}")
        out.append(f"| {op} | " + " | ".join(cells) + " |")
    out.append("")

    out += ["### Answers that held the best program of each run", ""]
    out += ["The program of every accepted answer is matched to the evaluation records by its hash. A run counts "
            "under \"several lines only\" when every answer that held its best program had a several-line thought. "
            "The matched budget reads each run at its first "
            + " or ".join(f"{n:,} ({env})" for env, n in doc["matched_budget"].items()) + " evaluation records.", ""]
    out += ["| Group | Budget | Several lines only | One line only | Both kinds | Not found |", "|---|---|--:|--:|--:|--:|"]
    sums = {"full": dict.fromkeys(ORIGINS, 0), "matched": dict.fromkeys(ORIGINS, 0)}
    for key in GROUPS:
        for budget in ("full", "matched"):
            made = groups[key][f"best_{budget}_from"]
            unknown = set(made) - set(ORIGINS)
            if unknown:
                raise SystemExit(f"{key}: unknown origin {unknown}")
            out.append(f"| {group_name(key)} | {budget} | " + " | ".join(str(made.get(o, 0)) for o in ORIGINS) + " |")
            for o in ORIGINS:
                sums[budget][o] += made.get(o, 0)
    for budget in ("full", "matched"):
        out.append(f"| All | {budget} | " + " | ".join(str(sums[budget][o]) for o in ORIGINS) + " |")
    out.append("")

    with_score = {k: sum(groups[g]["kept_with_score"][k] for g in GROUPS) for k in ("one line", "several lines")}
    in_code = [groups[g]["braces_in_code"]["one line"] for g in GROUPS]
    waiting = [groups[g]["checks"]["kept_answers_without_record"] for g in GROUPS]
    per_run_ok = all(r["kept"] - r["records"] == r["kept_answers_without_record"] for r in runs)
    out += ["### Consistency", ""]
    out += [f"- Runs made with the several-line rule: {sum(bool(r['thought_multiline']) for r in runs)} of {len(runs)}.",
            f"- Answers cut in the call log: {sum(groups[g]['checks']['answers_cut_in_log'] for g in GROUPS)}.",
            f"- Evaluation records not explained by a stored answer: "
            f"{sum(groups[g]['checks']['records_not_explained'] for g in GROUPS)}.",
            f"- Accepted answers without an evaluation record: {', '.join(str(n) for n in waiting)} per group "
            f"({sum(waiting)} in all). In every run this number equals the accepted answers minus the evaluation "
            f"records: {'yes' if per_run_ok else 'NO'}; they are the answers received but not yet evaluated when "
            "the run reached its budget.",
            f"- Accepted answers whose program has a score: {with_score['one line']:,} with a one-line thought and "
            f"{with_score['several lines']:,} with a several-line thought "
            f"({100 * with_score['several lines'] / sum(with_score.values()):.1f}% several lines).",
            f"- One-line answers whose first braces sit in the code and not in a thought, which the released rule "
            f"keeps as they are: {', '.join(str(n) for n in in_code)} per group.", ""]
    out += ["These are counts over the answers the runs received. They are not a replay of the search under the "
            "released rule, which would have gone on to ask for other answers.", ""]
    return out


def heuristic_tables(path: Path) -> list:
    doc = json.loads(path.read_text())
    results, seeds = doc["results"], doc["seeds"]
    versions = ", ".join(f"{name} {value}" for name, value in doc["versions"].items())
    out = ["## 2. Heuristic controller of the authors' template, with and without the no-op step", ""]
    out += [f"Source: `checks/{path.name}`, made by `overlay/example/mles_ecpg/heuristic_noop_check.py` "
            f"({versions}).", ""]
    out += ["The LunarLander-v3 template of the campaign leaves out the heuristic controller that the authors' "
            "template ships as its example body. The table scores that controller on the evaluation seeds "
            f"({seeds[0]} to {seeds[-1]}). The campaign evaluator takes one no-op step before the policy acts, as "
            "the original MLES task does; the ECPG executor does not.", ""]
    out += ["| | Median | Mean | Lowest | Highest | Episodes at 200 or more |", "|---|--:|--:|--:|--:|--:|"]
    for label in (WITH_STEP, COPY_WITH, COPY_WITHOUT):
        r = results[label]
        returns = r["returns"]
        if abs(statistics.median(returns) - r["median"]) > 1e-9 or len(returns) != len(seeds):
            raise SystemExit(f"{label}: the stored median does not match the stored returns")
        out.append(f"| {label[0].upper() + label[1:]} | {r['median']:.2f} | {r['mean']:.2f} | {r['min']:.2f} | "
                   f"{r['max']:.2f} | {sum(v >= SUCCESS_LEVEL for v in returns)} of {len(returns)} |")
    out.append("")
    same = results[WITH_STEP]["returns"] == results[COPY_WITH]["returns"]
    with_step, without = results[WITH_STEP]["returns"], results[COPY_WITHOUT]["returns"]
    change = [b - a for a, b in zip(with_step, without)]
    sides = [seed for seed, a, b in zip(seeds, with_step, without) if (a >= SUCCESS_LEVEL) != (b >= SUCCESS_LEVEL)]
    largest = max(range(len(change)), key=lambda i: abs(change[i]))
    out += [f"- The copy of the loop with the step gives exactly the returns of the campaign evaluator: "
            f"{'yes' if same else 'NO'}.",
            f"- Median with the step minus median without it: "
            f"{results[WITH_STEP]['median'] - results[COPY_WITHOUT]['median']:+.2f}.",
            f"- Episodes that change side of the 200 level: {len(sides)} of {len(seeds)} "
            f"(seeds {', '.join(str(s) for s in sides)}).",
            f"- Largest change of one episode: {abs(change[largest]):.2f} (seed {seeds[largest]}); median absolute "
            f"change: {statistics.median(abs(c) for c in change):.2f}; episodes with the same return: "
            f"{sum(c == 0 for c in change)}.", ""]
    out += ["| Seed | With the step | Without the step | Change |", "|--:|--:|--:|--:|"]
    for seed, a, b in zip(seeds, with_step, without):
        out.append(f"| {seed} | {a:.2f} | {b:.2f} | {b - a:+.2f} |")
    out.append("")
    out += ["This table is for this one controller. The step on the compared programs is in `stats/noop_step.md`.", ""]
    return out


EXTENDED = ("Swimmer-v5", "Pendulum-v1", "HalfCheetah-v5")


def cost_tables(path: Path) -> list:
    doc = json.loads(path.read_text())
    groups, order = {}, []
    for run in doc["runs"]:
        key = (run["env"], run["config"])
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(run)
    out = ["## 3. ECPG runs: wall-clock time and LLM calls of the published runs", ""]
    out += [f"Source: `checks/{path.name}`, made by `overlay/example/mles_ecpg/ecpg_published_cost.py` from the "
            f"{len(doc['runs'])} run folders that `{doc['replay_file']}` lists as published "
            f"({len(order)} configurations). The file `{path.stem}.out` is the printed output of the same job; it "
            "also holds the library versions of the environment of the ECPG campaigns.", ""]
    out += ["Hours of a run: from the time stamp in its folder name to its newest file. A run resumed after an "
            "interruption counts the idle time, which is why medians are used.", ""]
    out += ["| Configuration | Runs | Median hours per run | Median code-model calls | Median vision-model calls | "
            "Median of all LLM calls |", "|---|--:|--:|--:|--:|--:|"]
    medians, clean_medians, partial, repeated = {}, {}, 0, 0
    for key in order:
        runs = groups[key]
        hours = [r["hours"] for r in runs if r.get("hours") is not None]
        medians[key] = statistics.median(hours)
        versions = statistics.median(r["code_versions"] for r in runs)
        cut = [r for r in runs if r["code_versions"] < 0.5 * versions or r["prompts"].get("initial_policy", 0) == 0]
        more = [r for r in runs if r["code_versions"] > 1.25 * versions]
        partial, repeated = partial + len(cut), repeated + len(more)
        clean_medians[key] = statistics.median(r["hours"] for r in runs if r not in cut and r not in more)
        out.append(f"| {key[0]} {key[1]} | {len(hours)} | {medians[key]:.2f} | "
                   f"{statistics.median(r['code_calls'] for r in runs):,.0f} | "
                   f"{statistics.median(r['vision_calls'] for r in runs):,.0f} | "
                   f"{statistics.median(r['all_calls'] for r in runs):,.0f} |")
    out.append("")

    def totals(table: dict) -> tuple:
        ablation = sum(table[k] * len(groups[k]) for k in order if k[0] not in EXTENDED)
        extended = sum(table[k] * len(groups[k]) for k in order if k[0] in EXTENDED)
        prop, pod = ("Swimmer-v5", "prop"), ("Swimmer-v5", "pod_rep")
        at_prop = extended - table[pod] * len(groups[pod]) + table[prop] * len(groups[pod])
        return ablation, extended, at_prop

    ablation, extended, at_prop = totals(medians)
    clean = totals(clean_medians)
    ablation_medians = [medians[k] for k in order if k[0] not in EXTENDED]
    out += ["Totals, as the sum over configurations of the median hours per run times the number of runs:", ""]
    out += [f"- Ablation, {len(ablation_medians)} configurations: {ablation:,.0f} hours; the medians go from "
            f"{min(ablation_medians):.2f} to {max(ablation_medians):.2f} and their mean is "
            f"{statistics.mean(ablation_medians):.2f} hours.",
            f"- Extended, 6 configurations: {extended:,.0f} hours as measured. The Swimmer-v5 pod_rep runs were "
            f"interrupted and resumed (median {medians[('Swimmer-v5', 'pod_rep')]:.2f} hours); with their time taken "
            f"at the prop value the extended total is {at_prop:,.0f} hours.",
            f"- Ablation plus extended at the prop value: {ablation + at_prop:,.0f} hours.",
            f"- {partial} of the {len(doc['runs'])} folders hold less than half of the median number of code "
            f"versions of their configuration, or no initial prompt (a run resumed in a new folder), and {repeated} "
            f"hold more than 1.25 times that median (repeated work). Without these folders the three totals are "
            f"{clean[0]:,.0f}, {clean[2]:,.0f} and {clean[0] + clean[2]:,.0f} hours.", ""]
    by_type = doc["configurations"]["Pendulum-v1 pod_rep"]["prompt_files_by_type"]
    out += [f"Refinement prompts (`improve_policy`) in the 30 published Pendulum-v1 pod_rep runs: "
            f"{by_type['improve_policy']:,}.", ""]
    if doc.get("model_files"):
        out += ["Model files of the Ollama store, read from the manifest, the description and the parameter file "
                "of each tag:", "", "| Tag | Family | Size | Quantization | Parameters shipped with the model |",
                "|---|---|---|---|---|"]
        for m in doc["model_files"]:
            c, params = m.get("config") or {}, m.get("params") or {}
            shown = ", ".join(f"{k} {v}" for k, v in params.items() if k != "stop")
            out.append(f"| `{m['tag']}` | {c.get('model_family')} | {c.get('model_type')} | {c.get('file_type')} | {shown} |")
        out.append("")
    return out


def reacher_tables(path: Path) -> list:
    doc = json.loads(path.read_text())
    versions = ", ".join(f"{k} {v}" for k, v in doc["versions"].items())
    n, without = doc["draws"], doc["without_the_term"]
    return ["## 4. Reacher-v5: draws of the random term of the best policy", "",
            f"Source: `checks/{path.name}`, made by `ecpg_checks/reacher_draws.py` ({versions}).", "",
            "The policy draws an untrained projection in its constructor and blends it into the control signal with "
            "weight 0.7. Block medians on the evaluation seeds (42 to 62), ECPG executor:", "",
            f"- recorded score of the policy, from an unseeded draw: {doc['recorded']:.2f};",
            f"- NumPy seed 42 (Appendix B of the thesis): {doc['seed_42']['evaluation']:.2f}, and "
            f"{doc['seed_42']['held_out']:.2f} on the held-out seeds;",
            f"- without the term (weights and bias zero): {without['evaluation']:.2f}, and "
            f"{without['held_out']:.2f} on the held-out seeds;",
            f"- {n} draws (NumPy seeds 0 to {n - 1}): median of the block medians {doc['median_of_block_medians']:.2f}, "
            f"mean {doc['mean']:.2f}, best {doc['best']:.2f}, worst {doc['worst']:.2f};",
            f"- draws at the recorded score or better: {doc['draws_at_recorded_or_better']} of {n};",
            f"- draws better than the policy without the term: {doc['draws_better_than_without_the_term']} of {n}.", ""]


def benchmark_tables(path: Path) -> list:
    doc = json.loads(path.read_text())
    versions = ", ".join(f"{k} {v}" for k, v in doc["versions"].items())
    block, big = doc["policy"]["evaluation"], doc["policy"]["check_1050"]
    n = len(big["returns"])
    far, near = big["expensive_with_initial_angle_above_2_1"], big["expensive_with_initial_angle_up_to_2_1"]
    hard = [r for r in block["returns"] if r < doc["expensive_below"]]
    easy = [r for r in block["returns"] if r >= doc["expensive_below"]]
    out = ["## 5. Pendulum-v1: the best policy against a dynamic-programming benchmark", "",
           f"Source: `checks/{path.name}`, made by `ecpg_checks/pendulum_benchmark.py` ({versions}). The script is "
           "a second implementation, written from the description in the thesis; the published values (block median "
           "-121.52, mean over 1,050 episodes -138.72) come from the first one, which was not kept.", "",
           f"Policy, a new instance per episode. Evaluation seeds: median {block['median']:.2f}; {len(easy)} episodes "
           f"from {min(easy):.2f} to {max(easy):.2f} and {len(hard)} expensive ones (below {doc['expensive_below']:.0f}) "
           f"from {max(hard):.2f} to {min(hard):.2f} (seeds {', '.join(str(s) for s in block['expensive_seeds'])}). "
           f"Seeds {doc['seeds']['check_1050'][0]} to {doc['seeds']['check_1050'][1]}: mean {big['mean']:.2f}, median "
           f"{big['median']:.2f}, {big['expensive']} expensive of {n} ({100 * big['expensive'] / n:.1f}%); expensive in "
           f"{far[0]} of {far[1]} episodes that start beyond 2.1 rad ({100 * far[0] / far[1]:.1f}%) and in {near[0]} of "
           f"{near[1]} others ({100 * near[0] / near[1]:.1f}%).", "",
           "| Grid | Actions (updates / rollout) | Block median | The expensive episodes | Policy minus benchmark on them "
           "| Mean over the 1,050 episodes | Expensive of 1,050 |", "|---|---|--:|---|---|--:|--:|"]
    for b in doc["benchmark"].values():
        out.append(f"| {b['grid'][0]} x {b['grid'][1]} | {b['update_actions']} / {b['rollout_actions']} | "
                   f"{b['block_median']:.2f} | {', '.join(f'{v:.1f}' for v in b['expensive_block_returns'])} | "
                   f"{', '.join(f'{v:.1f}' for v in b['policy_minus_benchmark_on_expensive'])} | {b['mean_1050']:.2f} | "
                   f"{b['expensive_1050']} ({100 * b['expensive_1050'] / n:.1f}%) |")
    out.append("")
    return out


def best_policy_tables(paths: list) -> list:
    docs = [(p, json.loads(p.read_text())) for p in paths]
    out = ["## 6. The five best policies under two versions of the physics engine", "",
           "Source: " + " and ".join(f"`checks/{p.name}`" for p, _ in docs) + ", made by `ecpg_checks/best_policies.py` "
           "(ECPG executor, NumPy seeded with 42 before the policy is built). Median return on the evaluation seeds "
           "(42 to 62) / on the held-out seeds (100 to 120).", ""]
    heads = [f"gymnasium {d['versions']['gymnasium']}, mujoco {d['versions']['mujoco']}, numpy {d['versions']['numpy']}" for _, d in docs]
    out += ["| Environment | " + " | ".join(heads) + " |", "|---|" + "--:|" * len(docs)]
    for env in docs[0][1]["results"]:
        cells = [f"{d['results'][env]['evaluation']['median']:,.2f} / {d['results'][env]['held_out']['median']:,.2f}" for _, d in docs]
        out.append(f"| {env} | " + " | ".join(cells) + " |")
    out.append("")
    return out


def main() -> None:
    lines = ["# ECPG and MLES: checks made after the results pack", "",
             "Built by `stats/build_checks.py` from the files under `checks/`. Do not edit by hand.", ""]
    lines += thought_tables(newest("thought_rule_rates_*.json"))
    lines += heuristic_tables(newest("heuristic_noop_check_*.json"))
    lines += cost_tables(newest("ecpg_published_cost_*.json"))
    lines += reacher_tables(newest("reacher_draws_*.json"))
    lines += benchmark_tables(newest("pendulum_benchmark_*.json"))
    lines += best_policy_tables(sorted(CHECKS.glob("best_policies_*.json")))
    target = ROOT / "stats" / "checks.md"
    target.write_text("\n".join(lines).rstrip("\n") + "\n")
    print(f"Written: {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
