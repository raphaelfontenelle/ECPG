#!/usr/bin/env python3
"""The compared LunarLander-v3 programs, scored with and without the no-op step.

Why: the evaluator of the MLES runs takes one no-op step before the program acts, as the authors' task
does, and counts its reward; the ECPG executor has no such step. This script measures what the step is
worth on the programs the comparison is made of, in both directions:

  MLES   the best program of each of the 20 counted runs, at the full and at the matched budget, with
         the loop of the MLES-side evaluator: with the step, without it, and with the step but with the
         first previous state repeated (which separates "one frame later" from "no previous state");
  ECPG   the best policy of each of the 30 published prop runs, with the loop of the ECPG executor:
         without the step, and with one no-op step taken after every reset.

Both seed blocks are run: the evaluation seeds (42 to 62) and the held-out seeds (100 to 120).

Checks: the MLES returns with the step and the ECPG returns without it must equal the returns stored in
results/analysis/ by the cluster. The script stops with exit code 1 when they do not.

It reads only results/ and writes one JSON file. No model is called and no GPU is used.

  python3 evaluator_checks/noop_step_best.py --out checks/noop_step_best_<date>.json

The stored returns were made with gymnasium 1.3.0, numpy 1.26.4 and Box2D 2.3.10; with other versions
the check can fail.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loops import (BLOCKS, ENV_ID, STEP_REPEATED_STATE, WITH_STEP, WITHOUT_STEP, ecpg_block, mles_block,  # noqa: E402
                   versions)

ROOT = Path(__file__).resolve().parents[1]
MLES_MODES = (WITH_STEP, WITHOUT_STEP, STEP_REPEATED_STATE)
TOLERANCE = 1e-9
RANDOM = re.compile(r"\brandom\b")
STATE = re.compile(r"^\s*global\s|choose_action\.\w+\s*=|hasattr\(choose_action", re.M)


def newest(folder: Path, pattern: str, accept) -> dict:
    for path in sorted(folder.glob(pattern), reverse=True):
        doc = json.loads(path.read_text())
        if accept(doc):
            return doc
    raise SystemExit(f"no file {pattern} under {folder}")


def run_mles(job: tuple) -> tuple:
    sha1, source, block, mode = job
    return ("mles", sha1, block, mode), mles_block(source, block, mode)


def run_ecpg(job: tuple) -> tuple:
    run, code, block, noop = job
    return ("ecpg", run, block, noop), ecpg_block(code, block, noop)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", default=str(ROOT / "results"), help="the results folder of the pack")
    parser.add_argument("--out", required=True, help="JSON file to write")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    results, analysis = Path(args.results), Path(args.results) / "analysis"

    stored = {}
    for budget, pattern, accept in (("full", "heldout_2*.json", lambda d: not d.get("record_caps")),
                                    ("matched", "heldout_cap_*.json", lambda d: bool(d.get("record_caps")))):
        for r in newest(analysis, pattern, lambda d: not d.get("list_only") and accept(d))["runs"]:
            if r["env"] == ENV_ID and r.get("counted"):
                stored[(r["cond"], r["run"], budget)] = {"evaluation": r["evaluation_rerun_returns"],
                                                         "heldout": r["heldout"]["returns"],
                                                         "sha1": r["counted"]["best_sha1"]}
    programs, mles = {}, []
    with open(results / "mles_runs.csv") as handle:
        rows = [r for r in csv.DictReader(handle) if r["counted"] == "yes" and r["environment"] == ENV_ID]
    for r in sorted(rows, key=lambda r: (r["condition"], int(r["run"]))):
        folder = results / "mles" / r["condition"] / ENV_ID / r["folder"]
        for budget, name, column in (("full", "best_program.py", "best_sha1"),
                                     ("matched", f"best_program_first_{r['record_cap']}_records.py", "best_sha1_within_cap")):
            source = (folder / name).read_text()
            if hashlib.sha1(source.encode()).hexdigest() != r[column] or stored[(r["condition"], int(r["run"]), budget)]["sha1"] != r[column]:
                raise SystemExit(f"{folder / name}: the file, mles_runs.csv and the analysis file do not name the same program")
            programs[r[column]] = source
            mles.append({"condition": r["condition"], "run": int(r["run"]), "folder": r["folder"], "budget": budget,
                         "program_file": name, "sha1": r[column], "mentions_random": bool(RANDOM.search(source)),
                         "keeps_state_between_calls": bool(STATE.search(source))})
    ecpg_runs = [r for r in newest(analysis, "ecpg_heldout_*.json", lambda d: bool(d.get("runs")))["runs"] if r["env"] == ENV_ID]

    jobs_mles = [(sha1, source, block, mode) for sha1, source in programs.items() for block in BLOCKS for mode in MLES_MODES]
    jobs_ecpg = [(r["run"], r["policy_code"], block, noop) for r in ecpg_runs for block in BLOCKS for noop in (False, True)]
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        scored = dict(pool.map(run_mles, jobs_mles))
        scored.update(pool.map(run_ecpg, jobs_ecpg))

    worst = {"mles": 0.0, "ecpg": 0.0}
    problems = []
    for e in mles:
        for block in BLOCKS:
            cell = {}
            for mode in MLES_MODES:
                got = scored[("mles", e["sha1"], block, mode)]
                if got["problem"]:
                    problems.append(f"MLES {e['condition']} run {e['run']} {e['budget']} {block} {mode}: {got['problem']}")
                    continue
                cell[mode] = got["returns"]
                if mode == WITH_STEP:
                    cell["reward_of_step"] = got["reward_of_step"]
                    reference = stored[(e["condition"], e["run"], e["budget"])][block]
                    cell["largest_difference_from_stored"] = max(abs(a - b) for a, b in zip(got["returns"], reference))
                    worst["mles"] = max(worst["mles"], cell["largest_difference_from_stored"])
            e[block] = cell
    ecpg = []
    for r in ecpg_runs:
        e = {"run": r["run"], "folder": r["folder"], "published": r["published"], "uses_random": r["uses_random"]}
        for block, reference in (("evaluation", r["evaluation_block"]["returns"]), ("heldout", r["heldout"]["returns"])):
            cell = {}
            for noop, mode in ((False, WITHOUT_STEP), (True, WITH_STEP)):
                got = scored[("ecpg", r["run"], block, noop)]
                if got["problem"]:
                    problems.append(f"ECPG run {r['run']} {block} {mode}: {got['problem']}")
                    continue
                cell[mode] = got["returns"]
                if noop:
                    cell["reward_of_step"] = got["reward_of_step"]
                else:
                    cell["largest_difference_from_stored"] = max(abs(a - b) for a, b in zip(got["returns"], reference))
                    worst["ecpg"] = max(worst["ecpg"], cell["largest_difference_from_stored"])
            e[block] = cell
        ecpg.append(e)

    doc = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "versions": versions(), "environment": ENV_ID,
           "blocks": {name: [first, first + 20] for name, first in BLOCKS.items()},
           "seconds": round(time.time() - started, 1), "distinct_mles_programs": len(programs),
           "largest_difference_from_stored_returns": worst, "problems": problems, "mles": mles, "ecpg": ecpg}
    Path(args.out).write_text(json.dumps(doc, indent=1) + "\n")
    print(f"versions: {doc['versions']}")
    print(f"MLES: {len(mles)} program files, {len(programs)} distinct programs; ECPG: {len(ecpg)} policies; {doc['seconds']} s")
    print(f"largest difference from the stored returns: MLES with the step {worst['mles']}, ECPG without the step {worst['ecpg']}")
    print(f"blocks that failed: {len(problems)}")
    for line in problems:
        print("  " + line)
    print(f"written: {args.out}")
    if max(worst.values()) > TOLERANCE:
        print("CHECK FAILED: the stored returns are not reproduced (see the library versions in the header of this script).")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
