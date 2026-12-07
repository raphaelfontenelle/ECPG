#!/usr/bin/env python3
"""Wall-clock time and LLM calls of the published ECPG runs only.

Why: the thesis and the paper give the cost of the ECPG campaigns as the sum, over configurations,
of the median wall-clock time per run times 30 runs (about 6,400 GPU-hours: 5,064 for the six
extended campaigns and 1,316 for the 600 ablation runs). Those medians were taken over EVERY run
folder of a configuration, including interrupted runs and one batch that received no code. For
three ablation configurations more than half of the folders are not published runs. This script
measures the same quantity over the 30 published runs of each configuration, and counts the LLM
calls of those runs (the text says "on the order of 1,700 to 1,900" per extended run).

Which runs: the folders listed as used in the newest
logs/campaign/analysis/ecpg_selection_replay_*.json (26 configurations, 30 folders each).

For each folder:
  start        the time stamp in the folder name (as in extract_runtimes.py)
  end          the newest modification time of any file in the folder (as in extract_runtimes.py)
  end (state)  the modification time of checkpoints/experiment_state.json, a second reading
  LLM calls    the prompt files under prompts/, by type: initial_policy, variation,
               aggressive_variation and improve_policy each produce one code version; fix_errors
               repairs one; analyze_video is one vision-model call

With --models DIR it also prints, for every model tag of that Ollama store, the quantization and the
sampling parameters shipped with the model (the paper states them in its Section 3.4).

It only reads. It writes logs/campaign/analysis/ecpg_published_cost_<date>_<time>.json.
Python standard library only.

  python example/mles_ecpg/ecpg_published_cost.py
"""

import argparse
import json
import os
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAMP = re.compile(r"_(\d{8}_\d{6})$")
PROMPT_NAME = re.compile(r"^\d{8}_\d{6}_(?:\d+_)?(?:gen\d+_pop\d+_(?:iter\d+_)?)?(?P<type>.+)_prompt\.txt$")
GENERATING = ("initial_policy", "variation", "aggressive_variation", "improve_policy")
EXTENDED = ("Swimmer-v5", "Pendulum-v1", "HalfCheetah-v5")
# Medians over all folders of each configuration, as measured on 23 September 2026 (hours per run).
BEFORE = {
    ("LunarLander-v3", "BL"): 0.42, ("LunarLander-v3", "BL2"): 1.30, ("LunarLander-v3", "prop"): 4.19,
    ("LunarLander-v3", "ab1"): 4.60, ("LunarLander-v3", "ab2"): 2.52, ("LunarLander-v3", "ab3"): 1.35,
    ("LunarLander-v3", "ab4"): 1.18, ("LunarLander-v3", "pod_rep"): 1.35, ("LunarLander-v3", "metrics"): 3.94,
    ("LunarLander-v3", "full"): 3.68,
    ("Reacher-v5", "BL"): 0.36, ("Reacher-v5", "BL2"): 1.56, ("Reacher-v5", "prop"): 2.90,
    ("Reacher-v5", "ab1"): 3.20, ("Reacher-v5", "ab2"): 2.28, ("Reacher-v5", "ab3"): 1.38,
    ("Reacher-v5", "ab4"): 0.79, ("Reacher-v5", "pod_rep"): 1.43, ("Reacher-v5", "metrics"): 2.81,
    ("Reacher-v5", "full"): 2.61,
    ("Swimmer-v5", "prop"): 24.91, ("Swimmer-v5", "pod_rep"): 114.83,
    ("Pendulum-v1", "prop"): 53.66, ("Pendulum-v1", "pod_rep"): 19.90,
    ("HalfCheetah-v5", "prop"): 25.08, ("HalfCheetah-v5", "pod_rep"): 20.30,
}


def scan(folder: Path) -> dict:
    """One pass over a run folder: newest file time, state-file time, prompt files by type."""
    newest, files, state, counts = 0.0, 0, None, {}
    stack = [(str(folder), False)]
    while stack:
        path, in_prompts = stack.pop()
        try:
            entries = list(os.scandir(path))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    stack.append((entry.path, in_prompts or (path == str(folder) and entry.name == "prompts")))
                    continue
                modified = entry.stat(follow_symlinks=False).st_mtime
            except OSError:
                continue
            files += 1
            newest = max(newest, modified)
            if in_prompts and entry.name.endswith("_prompt.txt"):
                found = PROMPT_NAME.match(entry.name)
                kind = found.group("type") if found else "unrecognised name"
                counts[kind] = counts.get(kind, 0) + 1
            elif entry.name == "experiment_state.json" and os.path.basename(path) == "checkpoints":
                state = modified
    return {"newest": newest, "files": files, "state": state, "prompts": counts}


def measure(job: tuple) -> dict:
    outputs, env, config, name = job
    folder = Path(outputs) / name
    row = {"env": env, "config": config, "folder": name, "problem": None}
    stamp = STAMP.search(name)
    if not folder.is_dir():
        row["problem"] = "folder not found"
        return row
    if not stamp:
        row["problem"] = "no time stamp in the folder name"
        return row
    start = datetime.strptime(stamp.group(1), "%Y%m%d_%H%M%S").timestamp()
    seen = scan(folder)
    row.update(files=seen["files"], prompts=seen["prompts"],
               hours=(seen["newest"] - start) / 3600.0 if seen["newest"] > start else None,
               hours_state=(seen["state"] - start) / 3600.0 if seen["state"] and seen["state"] > start else None)
    if row["hours"] is None:
        row["problem"] = "no file newer than the start time"
    counts = seen["prompts"]
    row["code_versions"] = sum(counts.get(k, 0) for k in GENERATING)
    row["fix_prompts"] = counts.get("fix_errors", 0)
    row["vision_calls"] = counts.get("analyze_video", 0)
    row["code_calls"] = row["code_versions"] + row["fix_prompts"]
    row["all_calls"] = sum(counts.values())
    return row


def model_files(models_dir: str) -> list:
    """Sampling parameters and file description of every model tag in an Ollama model store, read from its files."""
    out = []
    base = Path(models_dir)
    for manifest in sorted((base / "manifests").glob("*/*/*/*")):
        if not manifest.is_file():
            continue
        tag = f"{manifest.parent.name}:{manifest.name}"
        entry = {"tag": tag, "config": None, "params": None, "problem": None}
        try:
            doc = json.loads(manifest.read_text())
            blob = lambda digest: base / "blobs" / digest.replace(":", "-")
            config = json.loads(blob(doc["config"]["digest"]).read_text())
            entry["config"] = {k: config.get(k) for k in ("model_format", "model_family", "model_type", "file_type")}
            for layer in doc.get("layers", []):
                if layer.get("mediaType", "").endswith(".params"):
                    entry["params"] = json.loads(blob(layer["digest"]).read_text())
        except Exception as error:
            entry["problem"] = f"{type(error).__name__}: {error}"[:160]
        out.append(entry)
    return out


def spread(values: list, digits: int = 0) -> str:
    if not values:
        return "-"
    return f"{statistics.mean(values):,.{digits}f} ({min(values):,.{digits}f} to {max(values):,.{digits}f})"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replay", help="selection replay file (default: the newest under logs/campaign/analysis)")
    parser.add_argument("--outputs", help="folder with the ECPG run folders (default: the one named in the replay file)")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--models", help="Ollama model store; when given, the sampling parameters of its model files are printed")
    args = parser.parse_args()
    analysis = ROOT / "logs" / "campaign" / "analysis"
    replay = Path(args.replay) if args.replay else (sorted(analysis.glob("ecpg_selection_replay_*.json")) or [None])[-1]
    if replay is None or not replay.is_file():
        print(f"No selection replay file found under {analysis}.")
        return 1
    doc = json.loads(replay.read_text())
    outputs = args.outputs or doc["outputs"]
    jobs = [(outputs, g["env"], g["config"], name) for g in doc["groups"] for name, _ in g["used_folders"]]
    models = model_files(args.models) if args.models else []
    if args.models:
        print(f"MODEL FILES IN {args.models} (read from the manifest, the description and the parameter file of each tag)")
        for m in models:
            if m["problem"]:
                print(f"  {m['tag']}: could not be read ({m['problem']})")
                continue
            c = m["config"]
            print(f"  {m['tag']}: family {c['model_family']}, size {c['model_type']}, quantization {c['file_type']}, format {c['model_format']}")
            print(f"      parameters shipped with the model: {json.dumps(m['params']) if m['params'] is not None else 'no parameter file'}")
        if not models:
            print("  no model manifest found")
        print()
    print("WALL-CLOCK TIME AND LLM CALLS OF THE PUBLISHED ECPG RUNS")
    print(f"Runs: {len(jobs)} folders of {len(doc['groups'])} configurations, from {replay.name}")
    print(f"Run folders under: {outputs}")
    began = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.threads)) as pool:
        rows = list(pool.map(measure, jobs))
    print(f"Read {sum(r.get('files', 0) for r in rows):,} files in {(time.time() - began) / 60:.1f} minutes")
    print()

    problems = [r for r in rows if r["problem"]]
    groups, order = {}, []
    for r in rows:
        key = (r["env"], r["config"])
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(r)

    print("1. HOURS PER RUN, published runs only (end = newest file; 'state' = end taken from the last checkpoint)")
    print(f"{'configuration':<26}{'runs':>5}{'median':>9}{'mean':>9}{'min':>8}{'max':>9}{'median (state)':>16}{'median before, all folders':>29}")
    summary, totals = {}, {"ablation": 0.0, "extended": 0.0, "ablation_state": 0.0, "extended_state": 0.0,
                           "ablation_before": 0.0, "extended_before": 0.0, "ablation_sum": 0.0, "extended_sum": 0.0}
    for key in order:
        hours = [r["hours"] for r in groups[key] if r.get("hours") is not None]
        state = [r["hours_state"] for r in groups[key] if r.get("hours_state") is not None]
        part = "extended" if key[0] in EXTENDED else "ablation"
        before = BEFORE.get(key)
        median = statistics.median(hours) if hours else None
        median_state = statistics.median(state) if state else None
        summary[f"{key[0]} {key[1]}"] = {"runs": len(hours), "median_hours": median, "mean_hours": statistics.mean(hours) if hours else None,
                                         "min_hours": min(hours) if hours else None, "max_hours": max(hours) if hours else None,
                                         "median_hours_state": median_state, "runs_with_state_file": len(state),
                                         "median_hours_before_all_folders": before}
        if median is not None:
            totals[part] += median * len(groups[key])
            totals[part + "_sum"] += sum(hours)
        if median_state is not None:
            totals[part + "_state"] += median_state * len(groups[key])
        if before is not None:
            totals[part + "_before"] += before * len(groups[key])
        cells = [f"{median:9.2f}{statistics.mean(hours):9.2f}{min(hours):8.2f}{max(hours):9.2f}" if hours else f"{'-':>35}",
                 f"{median_state:16.2f}" if median_state is not None else f"{'-':>16}",
                 f"{before:29.2f}" if before is not None else f"{'-':>29}"]
        print(f"{key[0] + ' ' + key[1]:<26}{len(hours):>5}" + "".join(cells))
    print()
    print("2. TOTALS: sum over configurations of (median hours per run x number of runs)")
    def at_prop(column: str, field: str) -> float:
        """Extended total with Swimmer-v5 pod_rep taken at the prop value, as the thesis and the paper do."""
        prop, pod = summary.get("Swimmer-v5 prop", {}).get(field), summary.get("Swimmer-v5 pod_rep", {}).get(field)
        return totals[column] if prop is None or pod is None else totals[column] - 30 * pod + 30 * prop
    adjusted = {"": at_prop("extended", "median_hours"), "_state": at_prop("extended_state", "median_hours_state"),
                "_before": at_prop("extended_before", "median_hours_before_all_folders")}
    totals.update({"extended_swimmer_pod_rep_at_prop" + k: v for k, v in adjusted.items()})
    print(f"{'':<52}{'published runs':>16}{'published, state':>18}{'before, all folders':>21}")
    print(f"{'ablation (20 configurations)':<52}{totals['ablation']:>16,.0f}{totals['ablation_state']:>18,.0f}{totals['ablation_before']:>21,.0f}")
    print(f"{'extended (6 configurations)':<52}{totals['extended']:>16,.0f}{totals['extended_state']:>18,.0f}{totals['extended_before']:>21,.0f}")
    print(f"{'extended, Swimmer-v5 pod_rep at the prop value':<52}{adjusted['']:>16,.0f}{adjusted['_state']:>18,.0f}{adjusted['_before']:>21,.0f}")
    print(f"{'ablation + extended at the prop value':<52}{totals['ablation'] + adjusted['']:>16,.0f}"
          f"{totals['ablation_state'] + adjusted['_state']:>18,.0f}{totals['ablation_before'] + adjusted['_before']:>21,.0f}")
    print("   The thesis and the paper use the reading of the last two lines (5,064 and about 6,400 before).")
    print(f"   Sum of the actual hours of the runs, which counts the idle time of resumed runs: ablation "
          f"{totals['ablation_sum']:,.0f}, extended {totals['extended_sum']:,.0f}.")
    print()
    print("3. LLM CALLS PER RUN, published runs: mean (smallest to largest)")
    print(f"{'configuration':<26}{'code versions':>26}{'fix prompts':>20}{'code-model calls':>26}{'vision-model calls':>26}{'all calls':>26}")
    for key in order:
        ok = [r for r in groups[key] if not r["problem"] or r.get("prompts") is not None]
        ok = [r for r in ok if "code_versions" in r]
        cols = [spread([r[k] for r in ok], 1 if k != "all_calls" else 1) for k in ("code_versions", "fix_prompts", "code_calls", "vision_calls", "all_calls")]
        summary[f"{key[0]} {key[1]}"]["calls"] = {k: {"mean": statistics.mean([r[k] for r in ok]) if ok else None,
                                                      "min": min([r[k] for r in ok]) if ok else None,
                                                      "max": max([r[k] for r in ok]) if ok else None}
                                                  for k in ("code_versions", "fix_prompts", "code_calls", "vision_calls", "all_calls")}
        print(f"{key[0] + ' ' + key[1]:<26}{cols[0]:>26}{cols[1]:>20}{cols[2]:>26}{cols[3]:>26}{cols[4]:>26}")
    print()
    print("3b. PROMPT FILES BY TYPE, total over the published runs of each configuration")
    kinds = GENERATING + ("fix_errors", "analyze_video")
    print(f"{'configuration':<26}" + "".join(f"{k:>22}" for k in kinds))
    for key in order:
        sums = {k: sum((r.get("prompts") or {}).get(k, 0) for r in groups[key]) for k in kinds}
        summary[f"{key[0]} {key[1]}"]["prompt_files_by_type"] = sums
        print(f"{key[0] + ' ' + key[1]:<26}" + "".join(f"{sums[k]:>22,}" for k in kinds))
    other = sorted({k for r in rows for k in (r.get("prompts") or {}) if k not in GENERATING + ("fix_errors", "analyze_video")})
    print(f"   Prompt types other than the six named above: {', '.join(other) if other else 'none'}")
    print()
    print(f"4. PROBLEMS: {len(problems)}")
    for r in problems[:20]:
        print(f"   {r['env']} {r['config']} {r['folder']}: {r['problem']}")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    analysis.mkdir(parents=True, exist_ok=True)
    target = analysis / f"ecpg_published_cost_{stamp}.json"
    target.write_text(json.dumps({"written": stamp, "replay_file": replay.name, "outputs": outputs, "totals": totals,
                                  "model_files": models, "configurations": summary, "runs": rows}, indent=1))
    print()
    print(f"Written: {target}")
    print("PUBLISHED COST COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
