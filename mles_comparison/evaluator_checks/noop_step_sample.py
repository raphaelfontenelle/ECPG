#!/usr/bin/env python3
"""A random sample of the programs the MLES LunarLander-v3 runs evaluated, scored with and without the no-op step.

Why: the best program of a run was chosen for its score on the evaluation seeds, so what it loses there
without the step mixes two things: the step, and the fact that it was chosen on exactly those episodes.
A sample drawn without regard to the score shows what the step is worth for a program of these runs in
general.

What it does:
  1. for every counted LunarLander-v3 run, lists the distinct programs that have a score among its
     first 600 evaluation records (the matched budget) and draws 40 of them at random (generator seeded
     with 20261206): 800 programs;
  2. scores each one on the evaluation seeds (42 to 62) and on the held-out seeds (100 to 120), with
     the loop of the MLES-side evaluator, with and without the step;
  3. checks that the returns with the step on the evaluation seeds equal the ones the run stored; the
     script stops with exit code 1 when they do not.

It reads only results/ and writes one JSON file. No model is called and no GPU is used; about five
minutes on two cores.

  python3 evaluator_checks/noop_step_sample.py --out checks/noop_step_sample_<date>.json

The stored returns were made with gymnasium 1.3.0, numpy 1.26.4 and Box2D 2.3.10.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loops import BLOCKS, ENV_ID, WITH_STEP, WITHOUT_STEP, mles_block, versions  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RECORD_CAP, PER_RUN, GENERATOR_SEED, TOLERANCE = 600, 40, 20261206, 1e-9


def run(job: tuple) -> tuple:
    key, source, block, mode = job
    return (key, block, mode), mles_block(source, block, mode)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", default=str(ROOT / "results"), help="the results folder of the pack")
    parser.add_argument("--out", required=True, help="JSON file to write")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    results = Path(args.results)
    with open(results / "mles_runs.csv") as handle:
        runs = [r for r in csv.DictReader(handle) if r["counted"] == "yes" and r["environment"] == ENV_ID]
    rng = random.Random(GENERATOR_SEED)
    programs, jobs = [], []
    for r in sorted(runs, key=lambda r: (r["condition"], int(r["run"]))):
        folder = results / "mles" / r["condition"] / ENV_ID / r["folder"]
        with gzip.open(folder / "evaluations.jsonl.gz", "rt") as handle:
            records = [json.loads(line) for line in handle][:RECORD_CAP]
        first = {}
        for record in records:
            if record.get("median_return") is not None and record["program_sha1"] not in first:
                first[record["program_sha1"]] = record
        with tarfile.open(folder / "programs.tar.gz") as tar:
            for sha1 in rng.sample(sorted(first), PER_RUN):
                source = tar.extractfile(f"programs/{sha1}.py").read().decode()
                key = f"{r['condition']}/{r['run']}/{sha1}"
                programs.append({"condition": r["condition"], "run": int(r["run"]), "sha1": sha1, "key": key,
                                 "stored_median": first[sha1]["median_return"], "stored": first[sha1]["returns"],
                                 "programs_with_a_score_in_the_first_records": len(first)})
                jobs += [(key, source, block, mode) for block in BLOCKS for mode in (WITH_STEP, WITHOUT_STEP)]
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        scored = dict(pool.map(run, jobs, chunksize=4))
    worst, problems = 0.0, []
    for p in programs:
        for block in BLOCKS:
            cell = {}
            for mode in (WITH_STEP, WITHOUT_STEP):
                got = scored[(p["key"], block, mode)]
                if got["problem"]:
                    problems.append(f"{p['key']} {block} {mode}: {got['problem']}")
                else:
                    cell[mode] = got["returns"]
            if block == "evaluation" and WITH_STEP in cell:
                cell["largest_difference_from_stored"] = max(abs(a - b) for a, b in zip(cell[WITH_STEP], p["stored"]))
                worst = max(worst, cell["largest_difference_from_stored"])
            p[block] = cell
        del p["stored"], p["key"]
    doc = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "versions": versions(), "environment": ENV_ID,
           "blocks": {name: [first, first + 20] for name, first in BLOCKS.items()},
           "record_cap": RECORD_CAP, "programs_per_run": PER_RUN, "generator_seed": GENERATOR_SEED,
           "seconds": round(time.time() - started, 1), "largest_difference_from_stored_returns": worst,
           "problems": problems, "programs": programs}
    Path(args.out).write_text(json.dumps(doc, indent=1) + "\n")
    print(f"versions: {doc['versions']}")
    print(f"{len(programs)} programs of {len(runs)} runs; {doc['seconds']} s")
    print(f"largest difference from the stored returns (with the step, evaluation seeds): {worst}")
    print(f"blocks that failed: {len(problems)}")
    for line in problems[:10]:
        print("  " + line)
    print(f"written: {args.out}")
    if worst > TOLERANCE:
        print("CHECK FAILED: the stored returns are not reproduced (see the library versions in the header of this script).")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
