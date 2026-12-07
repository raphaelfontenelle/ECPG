#!/usr/bin/env python3
"""Held-out check of the campaign: re-evaluate the best program of every completed run.

For each condition / environment / run number under logs/campaign it
  1. picks the run folder that counts: status "completed"; when a run number has more than one
     completed folder, the one that STARTED FIRST counts and the others are listed as not counted;
  2. finds the best program of the run: the highest median return in evaluations.jsonl
     (the first one on a tie), and says whether it was found within the sample budget;
  3. re-evaluates that program through the same SecureEvaluator path the search used, on
       - the 21 evaluation seeds (42+e), which must reproduce the 21 stored returns, and
       - the 21 held-out seeds (100+e), which the search never saw;
  4. prints one line per run and writes every number to logs/campaign/analysis/heldout_<stamp>.json.

It only reads the run folders; it writes inside logs/campaign/analysis/. No LLM and no GPU are used.

  python3 example/mles_ecpg/heldout_eval.py                  # whole campaign
  python3 example/mles_ecpg/heldout_eval.py --list-only      # the table of runs, no re-evaluation
  python3 example/mles_ecpg/heldout_eval.py --only B/Pendulum-v1
  python3 example/mles_ecpg/heldout_eval.py --cap LunarLander-v3=600 Pendulum-v1=1677
      # matched budget: the best program among the first N evaluation records of each run
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from llm4ad.base import SecureEvaluator                                                # noqa: E402
from llm4ad.task.machine_learning.lunar_lander_ecpg import LunarLanderECPGEvaluation  # noqa: E402
from llm4ad.task.machine_learning.pendulum_ecpg import PendulumECPGEvaluation         # noqa: E402

# Per-episode success criteria of the thesis (Appendix B): Gymnasium's "solved" level for
# LunarLander, the swing-up criterion for Pendulum.
ENVIRONMENTS = {
    "LunarLander-v3": {"evaluation": LunarLanderECPGEvaluation, "success": lambda r: r >= 200, "label": ">= 200"},
    "Pendulum-v1":    {"evaluation": PendulumECPGEvaluation,    "success": lambda r: r > -150, "label": "> -150"},
}
FOLDER = re.compile(r"^run_(\d+)_(\d{8}_\d{6})$")


def load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def read_records(run_dir: Path) -> list:
    """All evaluation records of a run, in the order they were written (1-based position added)."""
    path = run_dir / "evaluations.jsonl"
    records = []
    if path.exists():
        for line in path.read_text().splitlines():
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
    """Highest training median; the earliest record wins a tie."""
    scored = [r for r in records if r.get("mode", "training") == "training" and r.get("median_return") is not None]
    return max(scored, key=lambda r: (r["median_return"], -r["position"])) if scored else None


def block_stats(returns: list, success) -> dict:
    a = np.asarray(returns, dtype=float)
    return {"median": float(np.median(a)), "mean": float(a.mean()), "sd": float(a.std(ddof=1)),
            "min": float(a.min()), "p10": float(np.percentile(a, 10)), "p25": float(np.percentile(a, 25)),
            "success": int(sum(bool(success(r)) for r in a)), "episodes": int(a.size)}


def evaluate(env: str, max_steps: int, program: str, training: bool, scratch: Path, tag: str) -> dict:
    """One evaluation of 21 episodes, built exactly as run_ecpg.py builds the evaluator of a run."""
    records_path = scratch / f"{tag}.jsonl"
    task = ENVIRONMENTS[env]["evaluation"](whocall="mles", run_mode="Training", max_steps=max_steps,
                                           records_path=str(records_path))
    expected = list((task.instance_set if training else task.ins_to_be_solve_set).values())
    SecureEvaluator(task, debug_mode=False).evaluate_program(program, training_mode=training)
    lines = records_path.read_text().splitlines() if records_path.exists() else []
    if not lines:
        return {"returns": None, "seeds": expected, "problem": "no record written (timeout or crash)"}
    record = json.loads(lines[-1])
    if record.get("seeds") != expected:
        return {"returns": None, "seeds": record.get("seeds"), "problem": "unexpected seeds"}
    if record.get("returns") is None:
        return {"returns": None, "seeds": expected, "problem": f"failed on seeds {record.get('failed_seeds')}: "
                                                              f"{(record.get('failures') or [{}])[0].get('error', '')}"}
    return {"returns": record["returns"], "seeds": expected, "problem": None}


def scan(root: Path, only: str | None) -> list:
    """One entry per condition / environment / run number, with its folders sorted by start time."""
    groups = []
    for cond_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for env_dir in sorted(p for p in cond_dir.iterdir() if p.is_dir()):
            if env_dir.name not in ENVIRONMENTS or (only and only != f"{cond_dir.name}/{env_dir.name}"):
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
                               "duplicates": completed[1:],
                               "other": [f for f in folders if f["status"] != "completed"]})
    return groups


def describe(folder: dict, caps: dict | None = None) -> dict:
    """Numbers of one run folder that need no re-evaluation. With a cap, the best program is the best
    among the first cap evaluation records of the run."""
    run_dir = folder["dir"]
    meta = load_json(run_dir / "run_meta.json") or {}
    records = read_records(run_dir)
    budget = (meta.get("search") or {}).get("max_sample_nums")
    cap = (caps or {}).get(run_dir.parent.name)
    full = best_of(records)
    best = best_of(records[:cap]) if cap else full
    in_budget = best_of(records[:budget]) if budget else best
    info = {
        "folder": run_dir.name, "bundle": meta.get("bundle"), "model": (meta.get("llm") or {}).get("model"),
        "operators": (meta.get("search") or {}).get("operators"), "budget": budget,
        "max_steps": (meta.get("protocol") or {}).get("max_steps"),
        "samples_registered": folder["done"].get("samples_registered"), "llm_calls": folder["done"].get("llm_calls"),
        "llm_failures": folder["done"].get("llm_failures"),
        "hours": round(folder["done"].get("elapsed_seconds", 0) / 3600, 2),
        "records": len(records),
        "records_with_score": sum(1 for r in records if r.get("median_return") is not None),
        "distinct_programs": len({r.get("program_sha1") for r in records if r.get("program_sha1")}),
        "best": None, "best_position": None, "best_sha1": None, "record_cap": cap,
        "best_full_budget": full["median_return"] if full else None,
        "best_within_budget": in_budget["median_return"] if in_budget else None,
    }
    if best:
        info.update({"best": best["median_return"], "best_position": best["position"],
                     "best_sha1": best.get("program_sha1"), "best_returns": best.get("returns")})
    return info


def fmt(value, width=9, digits=2) -> str:
    return f"{value:>{width}.{digits}f}" if isinstance(value, (int, float)) else f"{'-':>{width}}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="logs/campaign", help="campaign directory, relative to the repository root")
    parser.add_argument("--only", default=None, help="one group only, for example B/Pendulum-v1")
    parser.add_argument("--list-only", action="store_true", help="print the table of runs without re-evaluating")
    parser.add_argument("--cap", nargs="*", default=[], metavar="ENV=N",
                        help="matched budget: use the best program among the first N evaluation records, per environment")
    args = parser.parse_args()

    caps = {}
    for item in args.cap:
        name, _, number = item.partition("=")
        if name not in ENVIRONMENTS or not number.isdigit() or int(number) < 1:
            sys.exit(f"--cap expects ENVIRONMENT=N with one of {sorted(ENVIRONMENTS)}, got {item!r}")
        caps[name] = int(number)
    root = Path(args.root) if Path(args.root).is_absolute() else REPO_ROOT / args.root
    if not root.is_dir():
        sys.exit(f"campaign directory not found: {root}")
    groups = scan(root, args.only)
    if not groups:
        sys.exit(f"no run folders found under {root}")

    print(f"Campaign: {root}")
    print("Counting rule: completed folders only; if a run number has several, the one that started first.")
    if caps:
        print("MATCHED BUDGET: best program among the first N evaluation records of each run: "
              + ", ".join(f"{name} N={n}" for name, n in sorted(caps.items()))
              + "  (column 'full' = best of the whole run, for reference)")
    print(f"{'cond env':<18}{'run':>4}{'records':>8}{'calls':>6}{'hours':>7}{'best 42+e':>11}{'at':>6}  "
          f"{'reproduced':<11}{'held 100+e':>11}{'mean':>9}{'min':>9}{'ok42':>6}{'ok100':>6}"
          + (f"{'full':>9}" if caps else "") + "  folder")
    results, problems = [], []
    with tempfile.TemporaryDirectory(prefix="heldout_") as scratch_name:
        scratch = Path(scratch_name)
        for g in groups:
            label = f"{g['cond']} {g['env']}"
            if g["counted"] is None:
                print(f"{label:<18}{g['run']:>4}  no completed folder "
                      f"({', '.join(f['dir'].name + ': ' + f['status'] for f in g['other']) or 'none'})", flush=True)
                results.append({"cond": g["cond"], "env": g["env"], "run": g["run"], "counted": None,
                                "other_folders": [{"folder": f["dir"].name, "status": f["status"]} for f in g["other"]]})
                problems.append(f"{label} run {g['run']}: no completed folder")
                continue
            info = describe(g["counted"], caps)
            entry = {"cond": g["cond"], "env": g["env"], "run": g["run"], "counted": info,
                     "duplicates": [describe(f, caps) for f in g["duplicates"]],
                     "other_folders": [{"folder": f["dir"].name, "status": f["status"]} for f in g["other"]]}
            success = ENVIRONMENTS[g["env"]]["success"]
            repro, held, ok42 = "-", None, None
            if info["best"] is not None:
                ok42 = block_stats(info["best_returns"], success)["success"]
            if info["best"] is None:
                repro = "no score"
                problems.append(f"{label} run {g['run']}: no scored evaluation")
            elif not args.list_only:
                program_path = g["counted"]["dir"] / "programs" / f"{info['best_sha1']}.py"
                if not program_path.exists():
                    repro = "no program"
                    problems.append(f"{label} run {g['run']}: program file {program_path.name} is missing")
                else:
                    program = program_path.read_text()
                    tag = f"{g['cond']}_{g['env']}_{g['run']:02d}"
                    again = evaluate(g["env"], info["max_steps"], program, True, scratch, tag + "_eval")
                    if again["returns"] is None:
                        repro = "FAILED"
                        problems.append(f"{label} run {g['run']}: evaluation-seed rerun: {again['problem']}")
                    else:
                        gap = float(np.max(np.abs(np.asarray(again["returns"]) - np.asarray(info["best_returns"]))))
                        repro = "exact" if gap <= 1e-9 else f"off {gap:.3g}"
                        entry["reproduction_max_abs_difference"] = gap
                        entry["evaluation_rerun_returns"] = again["returns"]
                        if gap > 1e-9:
                            problems.append(f"{label} run {g['run']}: rerun on the evaluation seeds differs from the "
                                            f"stored returns by up to {gap:.4g} (rerun median "
                                            f"{float(np.median(again['returns'])):.2f}, stored {info['best']:.2f})")
                    out = evaluate(g["env"], info["max_steps"], program, False, scratch, tag + "_held")
                    if out["returns"] is None:
                        problems.append(f"{label} run {g['run']}: held-out evaluation: {out['problem']}")
                        entry["heldout_problem"] = out["problem"]
                    else:
                        held = block_stats(out["returns"], success)
                        entry["heldout"] = dict(held, returns=out["returns"], seeds=out["seeds"])
            entry["evaluation_block"] = (dict(block_stats(info["best_returns"], success)) if info["best"] is not None else None)
            late = info["best_position"] is not None and info["budget"] and info["best_position"] > info["budget"]
            if late:
                problems.append(f"{label} run {g['run']}: the best score ({info['best']:.2f}) is record "
                                f"{info['best_position']}, after the budget of {info['budget']}; best within the budget: "
                                f"{info['best_within_budget']:.2f}")
            print(f"{label:<18}{g['run']:>4}{info['records']:>8}{str(info['llm_calls']):>6}{info['hours']:>7.2f}"
                  f"{fmt(info['best'], 11)}{str(info['best_position'] or '-'):>6}  {repro:<11}"
                  f"{fmt(held and held['median'], 11)}{fmt(held and held['mean'])}{fmt(held and held['min'])}"
                  f"{str(ok42 if ok42 is not None else '-'):>6}{str(held['success'] if held else '-'):>6}"
                  + (fmt(info["best_full_budget"]) if caps else "") + f"  {info['folder']}"
                  + ("  [best after budget]" if late else ""), flush=True)
            results.append(entry)

    print("\nGroups (counted runs only):")
    for cond, env in sorted({(r["cond"], r["env"]) for r in results}):
        rows = [r for r in results if r["cond"] == cond and r["env"] == env and r.get("counted")]
        best = [r["counted"]["best"] for r in rows if r["counted"]["best"] is not None]
        held = [r["heldout"]["median"] for r in rows if r.get("heldout")]
        line = f"  {cond} {env}: {len(rows)} runs"
        if best:
            line += f" | best on 42+e: mean {np.mean(best):.2f}, median {np.median(best):.2f}"
        if held:
            line += f" | held-out median: mean {np.mean(held):.2f}, median {np.median(held):.2f} ({len(held)} runs)"
        print(line)

    extra = [(r, d) for r in results for d in r.get("duplicates", [])]
    if extra:
        print("\nCompleted folders NOT counted (a folder of the same run number started earlier):")
        for r, d in extra:
            print(f"  {r['cond']} {r['env']} run {r['run']}: {d['folder']} | best on 42+e {fmt(d['best'], 0).strip()} "
                  f"| records {d['records']} | calls {d['llm_calls']}  (counted: {r['counted']['folder']})")
    unfinished = sum(len(r.get("other_folders", [])) for r in results)
    print(f"\nFolders without a completed run (interrupted or restarted, ignored): {unfinished}")
    print("Per-episode success: " + "; ".join(f"{env} {spec['label']}" for env, spec in ENVIRONMENTS.items())
          + "  (ok42 / ok100 = successful episodes out of 21 on each seed block)")
    if problems:
        print("\nCHECK THESE:")
        for line in problems:
            print("  - " + line)
    else:
        print("\nNo problem found.")

    out_dir = root / "analysis"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"heldout_{'cap_' if caps else ''}{time.strftime('%Y%m%d_%H%M%S')}.json"
    for r in results:  # the stored 21 returns stay in the file under evaluation_block
        if r.get("counted") and r["counted"].get("best_returns") is not None and r.get("evaluation_block") is not None:
            r["evaluation_block"]["returns"] = r["counted"].pop("best_returns")
        for d in r.get("duplicates", []):
            d.pop("best_returns", None)
    out_path.write_text(json.dumps({"root": str(root), "list_only": args.list_only, "record_caps": caps, "runs": results,
                                    "problems": problems}, indent=1))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
