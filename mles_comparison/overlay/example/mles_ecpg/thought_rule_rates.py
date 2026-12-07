#!/usr/bin/env python3
r"""What the multi-line {thought} rule changed in the campaign.

MLES as released takes the thought of an answer with re.findall(r'\{.*?\}', response)[0]: the first pair
of braces that opens and closes on ONE line. An answer with no such pair is dropped, code included
(mles.py: "if thought is None or func is None"). Every campaign run accepted line breaks inside the
braces (--thought-multiline). This script counts, from the stored answers, what that rule kept.

For every counted run under logs/campaign (status "completed"; the earliest folder of a run number, the
rule of heldout_eval.py) each logged answer goes through the authors' own parser and falls into one of:

    one line        a function and a {thought} on one line: kept by MLES as released and by the campaign
    several lines   a function, and a {thought} only with line breaks: kept by the campaign,
                    dropped by MLES as released
    no braces       a function but no {...} at all: dropped by both
    no function     no function could be taken from the answer: dropped by both
    no answer       the call returned nothing

The program built from a kept answer is then looked up in evaluations.jsonl by its hash, to see whether
it has a score and whether it is the best program of the run, at the full budget and among the first
600 (LunarLander-v3) or 1,677 (Pendulum-v1) evaluation records.

This is a count over the answers the runs actually received. It is not a replay of the search: a run
made with the released rule would have gone on to ask for other answers.

    python3 example/mles_ecpg/thought_rule_rates.py            # whole campaign
    python3 example/mles_ecpg/thought_rule_rates.py --only A/Pendulum-v1

It only reads the run folders; it writes logs/campaign/analysis/thought_rule_rates_<stamp>.json.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib
import json
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from llm4ad.base import SampleTrimmer, TextFunctionProgramConverter  # noqa: E402
from llm4ad.method.mles.sampler import MLESSampler                   # noqa: E402
import thought_rule                                                  # noqa: E402  (same directory)

EVALUATORS = {
    "Pendulum-v1": "llm4ad.task.machine_learning.pendulum_ecpg.evaluation",
    "LunarLander-v3": "llm4ad.task.machine_learning.lunar_lander_ecpg.evaluation",
}
MATCHED = {"LunarLander-v3": 600, "Pendulum-v1": 1677}   # code versions per ECPG run (matched budget)
FOLDER = re.compile(r"^run_(\d+)_(\d{8}_\d{6})$")
KINDS = ("one line", "several lines", "no braces", "no function", "no answer")
KEPT = ("one line", "several lines")

released_thought = MLESSampler.trim_thought_from_response   # the authors' rule; nothing here replaces it
campaign_thought = thought_rule.thought_multiline           # the rule of the campaign runs


def load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def scan(root: Path, only: str | None) -> list:
    """One entry per condition / environment / run number (same rule as heldout_eval.py)."""
    groups = []
    for cond_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for env_dir in sorted(p for p in cond_dir.iterdir() if p.is_dir()):
            if env_dir.name not in EVALUATORS or (only and only != f"{cond_dir.name}/{env_dir.name}"):
                continue
            by_run = {}
            for run_dir in sorted(p for p in env_dir.iterdir() if p.is_dir()):
                m = FOLDER.match(run_dir.name)
                if not m:
                    continue
                done = load_json(run_dir / "run_done.json") or {}
                by_run.setdefault(int(m.group(1)), []).append(
                    {"dir": run_dir, "started": m.group(2), "status": done.get("status", "no run_done.json"), "done": done})
            for run, folders in sorted(by_run.items()):
                folders.sort(key=lambda f: f["started"])
                completed = [f for f in folders if f["status"] == "completed"]
                groups.append({"cond": cond_dir.name, "env": env_dir.name, "run": run,
                               "counted": completed[0] if completed else None,
                               "duplicates": len(completed[1:]),
                               "other": len([f for f in folders if f["status"] != "completed"])})
    return groups


def read_records(run_dir: Path) -> list:
    """Evaluation records in the order written, with their 1-based position (as heldout_eval.py)."""
    records = []
    for line in (run_dir / "evaluations.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except Exception:
            record = {"unreadable": True}
        record["position"] = len(records) + 1
        records.append(record)
    return records


def best_of(records: list):
    """Highest training median; the earliest record wins a tie (as heldout_eval.py)."""
    scored = [r for r in records if r.get("mode", "training") == "training" and r.get("median_return") is not None]
    return max(scored, key=lambda r: (r["median_return"], -r["position"])) if scored else None


def sort_answer(response, template: str) -> tuple:
    """(kind, hash of the program a kept answer builds or None, True when the braces taken as the thought
    start after the function starts, that is, they are code and the answer has no thought before its code)."""
    if response is None:
        return "no answer", None, False
    try:
        code = SampleTrimmer.trim_preface_of_function(response)
        function = SampleTrimmer.sample_to_function(code, template)
    except Exception:
        function = None
    if function is None:
        return "no function", None, False
    one_line = released_thought(response)
    if one_line is None and campaign_thought(response) is None:
        return "no braces", None, False
    program = TextFunctionProgramConverter.function_to_program(function, template)
    digest = None if program is None else hashlib.sha1(str(program).encode("utf-8")).hexdigest()
    first_def = re.search(r"^def\s", response, re.M)
    if one_line is None:
        in_code = bool(first_def) and re.search(r"\{.*?\}", response, re.DOTALL).start() > first_def.start()
        return "several lines", digest, in_code
    in_code = bool(first_def) and re.search(r"\{.*?\}", response).start() > first_def.start()
    return "one line", digest, in_code


def analyse(run_dir: Path, env: str, template: str) -> dict:
    meta = load_json(run_dir / "run_meta.json") or {}
    records = read_records(run_dir)
    scored = {}                                    # program hash -> first record with a score
    for record in records:
        if record.get("median_return") is not None and record.get("program_sha1"):
            scored.setdefault(record["program_sha1"], record)
    recorded = {r.get("program_sha1") for r in records if r.get("program_sha1")}
    bests = {"full": best_of(records), "matched": best_of(records[:MATCHED[env]])}

    kinds = collections.Counter()
    by_operator = collections.defaultdict(collections.Counter)
    with_score = collections.Counter()
    origin = {name: collections.Counter() for name in bests}    # kinds of the answers that built each best program
    in_code_count = collections.Counter()
    cut = no_record = 0
    seen = set()
    with (run_dir / "llm_calls.jsonl").open() as handle:
        for line in handle:
            if not line.strip():
                continue
            call = json.loads(line)
            response = call.get("response")
            if response is not None and call.get("response_len") is not None and call["response_len"] > len(response):
                cut += 1
            kind, digest, in_code = sort_answer(response, template)
            kinds[kind] += 1
            by_operator[call.get("operator") or "not labelled"][kind] += 1
            in_code_count[kind] += in_code
            if kind in KEPT:
                if digest in scored:
                    with_score[kind] += 1
                if digest not in recorded:
                    no_record += 1
                seen.add(digest)
                for name, best in bests.items():
                    if best is not None and digest == best.get("program_sha1"):
                        origin[name][kind] += 1

    def where_from(name: str) -> str:
        made = origin[name]
        if not made:
            return "not found among the answers"
        if made["one line"] == 0:
            return "several lines only"
        return "one line" if made["several lines"] == 0 else "both kinds"

    kept = kinds["one line"] + kinds["several lines"]
    return {
        "folder": run_dir.name, "thought_multiline": (meta.get("search") or {}).get("thought_multiline"),
        "calls": sum(kinds.values()), "kinds": {k: kinds[k] for k in KINDS},
        "kept": kept, "share_several_lines": (kinds["several lines"] / kept) if kept else None,
        "kept_with_score": {k: with_score[k] for k in KEPT},
        "braces_in_code": {k: in_code_count[k] for k in KEPT},
        "by_operator": {op: {k: c[k] for k in KINDS} for op, c in sorted(by_operator.items())},
        "best_full": None if bests["full"] is None else bests["full"]["median_return"],
        "best_full_from": where_from("full"),
        "best_matched": None if bests["matched"] is None else bests["matched"]["median_return"],
        "best_matched_from": where_from("matched"),
        "answers_cut_in_log": cut, "kept_answers_without_record": no_record,
        "records": len(records), "records_not_explained": len(recorded - seen),
    }


def pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:5.1f}%" if whole else "    -"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", default="logs/campaign", help="campaign directory, relative to the repository root")
    parser.add_argument("--only", help="one group, as CONDITION/ENVIRONMENT (for example A/Pendulum-v1)")
    args = parser.parse_args()
    root = (REPO_ROOT / args.root).resolve()
    if not root.is_dir():
        sys.exit(f"campaign directory not found: {root}")

    # The two rules must behave as described before anything is counted.
    assert released_thought("{a\nb}\ndef f(): pass") is None and released_thought("{a}") == "{a}", "released rule is not the one-line rule"
    assert campaign_thought("{a\nb}") == "{a\nb}", "campaign rule does not accept line breaks"

    templates = {env: importlib.import_module(module).template_program for env, module in EVALUATORS.items()}
    groups = scan(root, args.only)
    counted = [g for g in groups if g["counted"]]
    print(f"Counted runs: {len(counted)}   completed folders not counted: {sum(g['duplicates'] for g in groups)}   "
          f"folders without a completed run: {sum(g['other'] for g in groups)}")
    print("Kinds: one line = kept by MLES as released; several lines = kept only because the campaign accepted line breaks.\n")
    print(f"{'group':<18}{'run':>4}{'calls':>7}{'kept':>7}{'one line':>10}{'several':>9}{'share':>8}   best program from (full budget | matched budget)")

    out = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "root": str(root), "matched_budget": MATCHED, "runs": [], "groups": {}}
    totals = collections.defaultdict(lambda: {"kinds": collections.Counter(), "with_score": collections.Counter(),
                                              "operators": collections.defaultdict(collections.Counter),
                                              "best_full": collections.Counter(), "best_matched": collections.Counter(),
                                              "runs": 0, "in_code": collections.Counter(), "problems": collections.Counter()})
    for g in counted:
        label = f"{g['cond']}/{g['env']}"
        info = analyse(g["counted"]["dir"], g["env"], templates[g["env"]])
        info.update({"condition": g["cond"], "environment": g["env"], "run": g["run"],
                     "llm_calls_in_run_done": g["counted"]["done"].get("llm_calls")})
        out["runs"].append(info)
        t = totals[label]
        t["runs"] += 1
        t["kinds"].update(info["kinds"])
        t["with_score"].update(info["kept_with_score"])
        t["in_code"].update(info["braces_in_code"])
        for op, c in info["by_operator"].items():
            t["operators"][op].update(c)
        t["best_full"][info["best_full_from"]] += 1
        t["best_matched"][info["best_matched_from"]] += 1
        for key in ("answers_cut_in_log", "kept_answers_without_record", "records_not_explained"):
            t["problems"][key] += info[key]
        if info["thought_multiline"] is not True:
            t["problems"]["runs_not_made_with_the_multi_line_rule"] += 1
        if info["llm_calls_in_run_done"] not in (None, info["calls"]):
            t["problems"]["runs_whose_call_count_differs_from_run_done"] += 1
        k = info["kinds"]
        print(f"{label:<18}{g['run']:>4}{info['calls']:>7}{info['kept']:>7}{k['one line']:>10}{k['several lines']:>9}"
              f"{pct(k['several lines'], info['kept']):>8}   {info['best_full_from']} | {info['best_matched_from']}")

    print("\n================ per condition and environment (all counted runs together) ================")
    for label, t in totals.items():
        k = t["kinds"]
        calls, kept = sum(k.values()), k["one line"] + k["several lines"]
        scored = t["with_score"]["one line"] + t["with_score"]["several lines"]
        print(f"\n{label}: {t['runs']} runs, {calls} answers logged")
        print(f"   kept by the campaign (function and thought found): {kept} ({pct(kept, calls).strip()} of the answers)")
        print(f"      thought on one line (MLES as released keeps them):       {k['one line']:>6} ({pct(k['one line'], kept).strip()})")
        print(f"      thought over several lines (MLES as released drops them): {k['several lines']:>5} ({pct(k['several lines'], kept).strip()})")
        print(f"   dropped by both rules: no braces {k['no braces']}, no function {k['no function']}, no answer {k['no answer']}")
        print(f"   kept answers whose program has a score: {scored}; of these, thought over several lines: "
              f"{t['with_score']['several lines']} ({pct(t['with_score']['several lines'], scored).strip()})")
        print(f"   kept answers with no thought before the code (the braces taken as the thought are code): "
              f"one line {t['in_code']['one line']}, several lines {t['in_code']['several lines']}")
        print("   by operator (kept: one line / several lines / share several lines):")
        for op, c in sorted(t["operators"].items()):
            kept_op = c["one line"] + c["several lines"]
            print(f"      {op:<15}{c['one line']:>6} /{c['several lines']:>6} / {pct(c['several lines'], kept_op).strip()}")
        print(f"   best program of the run, full budget, built from answers with: {dict(t['best_full'])}")
        print(f"   best program of the run, matched budget, built from answers with: {dict(t['best_matched'])}")
        problems = {key: n for key, n in t["problems"].items() if n}
        print("   checks: " + ("all clean" if not problems else f"LOOK AT THIS: {problems}"))
        out["groups"][label] = {"runs": t["runs"], "kinds": {x: k[x] for x in KINDS}, "kept": kept,
                                "share_several_lines": (k["several lines"] / kept) if kept else None,
                                "kept_with_score": {x: t["with_score"][x] for x in KEPT},
                                "braces_in_code": {x: t["in_code"][x] for x in KEPT},
                                "by_operator": {op: {x: c[x] for x in KINDS} for op, c in sorted(t["operators"].items())},
                                "best_full_from": dict(t["best_full"]), "best_matched_from": dict(t["best_matched"]),
                                "checks": dict(t["problems"])}

    analysis = root / "analysis"
    analysis.mkdir(exist_ok=True)
    target = analysis / f"thought_rule_rates_{time.strftime('%Y%m%d_%H%M%S')}.json"
    target.write_text(json.dumps(out, indent=1))
    print(f"\nWritten: {target}")
    print("THOUGHT RULE RATES COMPLETE")


if __name__ == "__main__":
    main()
