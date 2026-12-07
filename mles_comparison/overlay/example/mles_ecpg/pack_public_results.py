#!/usr/bin/env python3
"""Build the results pack of the MLES campaign: the files a reader needs to check the paper's numbers.

READS   logs/campaign (run folders and analysis files), the manifest files of the Ollama model store,
        and the state of this git checkout.
WRITES  only these three, under --out-root (default: the folder that contains the MLES repository):
          ecpg_mles_public_pack_<stamp>/     the pack, as a folder
          ecpg_mles_public_pack.tgz          the same as one archive (replaced each time this runs)
          ecpg_mles_public_pack_small.tgz    the pack without the two bulky kinds of file
Nothing inside logs/campaign, the MLES repository or the ECPG outputs is created, changed or deleted.

What goes into the pack
  mles/<condition>/<environment>/<run folder>/   for every COMPLETED run folder:
        run_meta.json, run_done.json              copied as they are
        evaluations.jsonl.gz                      every evaluated program: 21 returns, median, seeds
        programs.tar.gz                           every distinct program of the run
        best_program.py                           highest median of the run (earliest on a tie)
        best_program_first_<N>_records.py         the same among the first N evaluation records
  mles_runs.csv                 one line per completed run folder, counted or not
  mles_folders_not_completed.csv
  analysis/                     the analysis files of logs/campaign/analysis
  ecpg/prop_best_policies/      the best policy of each published ECPG prop run (from ecpg_heldout_*.json)
  ecpg/prop_runs.csv
  environment/                  Python packages, git commit of the MLES code, Ollama version, model digests
  MANIFEST.json                 every file of the pack with its size and SHA-256, and the cross-checks

Run it inside the llm4ad_mles environment, so that the package list is the one the campaign used:
  python3 example/mles_ecpg/pack_public_results.py
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENVIRONMENTS = ("LunarLander-v3", "Pendulum-v1")
DEFAULT_CAPS = {"LunarLander-v3": 600, "Pendulum-v1": 1677}   # mean number of code versions per ECPG run
FOLDER = re.compile(r"^run_(\d+)_(\d{8}_\d{6})$")
MODEL_FAMILIES = ("qwen3-coder", "qwen3-vl")
BULKY = ("programs.tar.gz", "evaluations.jsonl.gz")


def load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def read_records(run_dir: Path) -> list:
    """Same reading as heldout_eval.py: file order is the record order (1-based position)."""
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
    """Same rule as heldout_eval.py: highest training median; the earliest record wins a tie."""
    scored = [r for r in records if r.get("mode", "training") == "training" and r.get("median_return") is not None]
    return max(scored, key=lambda r: (r["median_return"], -r["position"])) if scored else None


def scan(root: Path) -> list:
    """Same counting rule as heldout_eval.py: completed folders only; the one that started first counts."""
    groups = []
    for cond_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for env_dir in sorted(p for p in cond_dir.iterdir() if p.is_dir()):
            if env_dir.name not in ENVIRONMENTS:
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
                               "counted": completed[0] if completed else None, "duplicates": completed[1:],
                               "other": [f for f in folders if f["status"] != "completed"]})
    return groups


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pack_run(folder: dict, dest: Path, cap: int | None) -> dict:
    """Copy one completed run folder into the pack. Returns the line of mles_runs.csv."""
    run_dir = folder["dir"]
    dest.mkdir(parents=True)
    meta = load_json(run_dir / "run_meta.json") or {}
    for name in ("run_meta.json", "run_done.json"):
        if (run_dir / name).exists():
            shutil.copyfile(run_dir / name, dest / name)
    source = run_dir / "evaluations.jsonl"
    if source.exists():
        with open(source, "rb") as fin, open(dest / "evaluations.jsonl.gz", "wb") as raw:
            with gzip.GzipFile(filename="evaluations.jsonl", fileobj=raw, mode="wb", mtime=0) as fout:
                shutil.copyfileobj(fin, fout)
    programs = sorted((run_dir / "programs").glob("*.py")) if (run_dir / "programs").is_dir() else []
    with tarfile.open(dest / "programs.tar.gz", "w:gz") as tar:
        for path in programs:
            tar.add(path, arcname=f"programs/{path.name}")
    records = read_records(run_dir)
    full = best_of(records)
    capped = best_of(records[:cap]) if cap else None
    missing = []
    for record, name in ((full, "best_program.py"), (capped, f"best_program_first_{cap}_records.py")):
        if record is None:
            continue
        program = run_dir / "programs" / f"{record.get('program_sha1')}.py"
        if program.exists():
            shutil.copyfile(program, dest / name)
        else:
            missing.append(name)
    done = folder["done"]
    return {
        "folder": run_dir.name, "records": len(records),
        "records_with_score": sum(1 for r in records if r.get("median_return") is not None),
        "distinct_programs_in_records": len({r.get("program_sha1") for r in records if r.get("program_sha1")}),
        "program_files": len(programs),
        "best_median": full["median_return"] if full else None, "best_record": full["position"] if full else None,
        "best_sha1": full.get("program_sha1") if full else None,
        "record_cap": cap, "best_median_within_cap": capped["median_return"] if capped else None,
        "best_record_within_cap": capped["position"] if capped else None,
        "best_sha1_within_cap": capped.get("program_sha1") if capped else None,
        "samples_registered": done.get("samples_registered"), "llm_calls": done.get("llm_calls"),
        "llm_failures": done.get("llm_failures"), "llm_refusals": done.get("llm_refusals"),
        "hours": round(done.get("elapsed_seconds", 0) / 3600, 2), "finished": done.get("finished"),
        "model": (meta.get("llm") or {}).get("model"), "operators": ",".join((meta.get("search") or {}).get("operators") or []),
        "sample_budget": (meta.get("search") or {}).get("max_sample_nums"), "bundle": meta.get("bundle"),
        "program_files_missing": ";".join(missing),
    }


def command(args: list, cwd: Path | None = None, timeout: int = 120) -> dict:
    try:
        out = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return {"command": " ".join(args), "returncode": out.returncode, "stdout": out.stdout.strip(), "stderr": out.stderr.strip()[:500]}
    except Exception as error:
        return {"command": " ".join(args), "returncode": None, "stdout": "", "stderr": f"{type(error).__name__}: {error}"}


def model_manifests(models_dir: Path) -> dict:
    """Identity of the model files: the manifest of each model tag in the Ollama store, and its layers."""
    base = models_dir / "manifests"
    info = {"models_dir": str(models_dir), "found": base.is_dir(), "models": []}
    if not base.is_dir():
        return info
    for path in sorted(p for p in base.rglob("*") if p.is_file() and p.parent.name in MODEL_FAMILIES):
        raw = path.read_bytes()
        doc = None
        try:
            doc = json.loads(raw)
        except Exception:
            pass
        layers = []
        for layer in ((doc or {}).get("layers") or []):
            blob = models_dir / "blobs" / str(layer.get("digest", "")).replace(":", "-")
            layers.append({"mediaType": layer.get("mediaType"), "digest": layer.get("digest"), "size": layer.get("size"),
                           "blob_present": blob.exists(),
                           "blob_modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(blob.stat().st_mtime)) if blob.exists() else None})
        info["models"].append({
            "model": f"{path.parent.name}:{path.name}", "manifest": str(path.relative_to(base)),
            "manifest_sha256": hashlib.sha256(raw).hexdigest(),
            "manifest_modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(path.stat().st_mtime)),
            "config_digest": ((doc or {}).get("config") or {}).get("digest"), "layers": layers})
    return info


def campaign_sizes(root: Path) -> list:
    """Where the bytes of logs/campaign are, by kind of file."""
    kinds = {}
    for folder, _, files in os.walk(root):
        in_programs = os.path.basename(folder) == "programs"
        for name in files:
            if in_programs and name.endswith(".py"):
                kind = "programs/*.py"
            elif name in ("evaluations.jsonl", "llm_calls.jsonl", "run_meta.json", "run_done.json"):
                kind = name
            else:
                kind = "*" + (os.path.splitext(name)[1] or " (no extension)")
            try:
                size = os.path.getsize(os.path.join(folder, name))
            except OSError:
                continue
            entry = kinds.setdefault(kind, [0, 0])
            entry[0] += 1
            entry[1] += size
    return sorted(([kind, n, size] for kind, (n, size) in kinds.items()), key=lambda row: -row[2])


def write_csv(path: Path, rows: list) -> None:
    if not rows:
        path.write_text("")
        return
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mb(size: int) -> str:
    return f"{size / 1e6:.1f} MB"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--campaign", default=str(REPO_ROOT / "logs" / "campaign"))
    parser.add_argument("--out-root", default=str(REPO_ROOT.parent), help="where the pack folder and the archives are written")
    parser.add_argument("--ollama-bin", default=os.environ.get("OLLAMA_BIN", "ollama"), help="the ollama program (default: $OLLAMA_BIN, else ollama on the PATH)")
    parser.add_argument("--ollama-models", default=os.environ.get("OLLAMA_MODELS", str(Path.home() / ".ollama" / "models")),
                        help="model store of Ollama (default: $OLLAMA_MODELS, else ~/.ollama/models)")
    parser.add_argument("--cap", nargs="*", default=None, metavar="ENV=N",
                        help="matched budget per environment (default: LunarLander-v3=600 Pendulum-v1=1677)")
    args = parser.parse_args()
    caps = dict(DEFAULT_CAPS)
    for item in args.cap or []:
        name, _, number = item.partition("=")
        if name not in ENVIRONMENTS or not number.isdigit():
            sys.exit(f"--cap expects ENVIRONMENT=N, got {item!r}")
        caps[name] = int(number)
    root, out_root = Path(args.campaign), Path(args.out_root)
    if not root.is_dir():
        sys.exit(f"campaign directory not found: {root}")
    if not out_root.is_dir():
        sys.exit(f"output directory not found: {out_root}")
    if root.resolve() in [out_root.resolve(), *out_root.resolve().parents]:
        sys.exit("the output directory must not be inside the campaign directory")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    pack = out_root / f"ecpg_mles_public_pack_{stamp}"
    pack.mkdir()
    print(f"Campaign (read only): {root}")
    print(f"Pack folder:          {pack}")
    checks, problems = [], []

    # 1. MLES run folders
    groups = scan(root)
    rows, not_completed = [], []
    print(f"\n{'cond env':<18}{'run':>4}  {'counted':<8}{'records':>8}{'programs':>9}{'best':>10}{'at':>6}{'best in cap':>12}{'at':>6}  folder")
    for g in groups:
        for folder, counted in ([(g["counted"], "yes")] if g["counted"] else []) + [(d, "no") for d in g["duplicates"]]:
            row = {"condition": g["cond"], "environment": g["env"], "run": g["run"], "counted": counted}
            row.update(pack_run(folder, pack / "mles" / g["cond"] / g["env"] / folder["dir"].name, caps.get(g["env"])))
            rows.append(row)
            fmt = lambda v: f"{v:.2f}" if isinstance(v, (int, float)) else "-"
            print(f"{g['cond'] + ' ' + g['env']:<18}{g['run']:>4}  {counted:<8}{row['records']:>8}{row['program_files']:>9}"
                  f"{fmt(row['best_median']):>10}{str(row['best_record'] or '-'):>6}{fmt(row['best_median_within_cap']):>12}"
                  f"{str(row['best_record_within_cap'] or '-'):>6}  {row['folder']}", flush=True)
            if row["program_files_missing"]:
                problems.append(f"{g['cond']} {g['env']} run {g['run']}: program file missing for {row['program_files_missing']}")
            if row["distinct_programs_in_records"] != row["program_files"]:
                problems.append(f"{g['cond']} {g['env']} run {g['run']} ({row['folder']}): {row['distinct_programs_in_records']} "
                                f"distinct programs in the records, {row['program_files']} program files")
        for f in g["other"]:
            not_completed.append({"condition": g["cond"], "environment": g["env"], "run": g["run"], "folder": f["dir"].name,
                                  "status": f["status"], "evaluation_records": len(read_records(f["dir"]))})
        if g["counted"] is None:
            problems.append(f"{g['cond']} {g['env']} run {g['run']}: no completed folder")
    write_csv(pack / "mles_runs.csv", rows)
    write_csv(pack / "mles_folders_not_completed.csv", not_completed)
    counted_rows = [r for r in rows if r["counted"] == "yes"]
    print(f"\nCompleted run folders packed: {len(rows)} ({len(counted_rows)} counted, {len(rows) - len(counted_rows)} not counted); "
          f"folders without a completed run (listed, not packed): {len(not_completed)}")

    # 2. analysis files, and cross-checks against them
    analysis_src = root / "analysis"
    analysis_files = sorted(analysis_src.glob("*.json")) if analysis_src.is_dir() else []
    (pack / "analysis").mkdir()
    for path in analysis_files:
        shutil.copyfile(path, pack / "analysis" / path.name)
    print(f"Analysis files copied: {len(analysis_files)}" + (": " + ", ".join(p.name for p in analysis_files) if analysis_files else ""))

    def newest(pattern: str, accept) -> tuple:
        for path in sorted(analysis_src.glob(pattern), reverse=True) if analysis_src.is_dir() else []:
            doc = load_json(path)
            if doc is not None and accept(doc):
                return path, doc
        return None, None

    by_key = {(r["condition"], r["environment"], r["run"]): r for r in counted_rows}
    for label, pattern, accept, field in (
            ("held-out file (full budget)", "heldout_2*.json", lambda d: not d.get("list_only") and not d.get("record_caps") and len(d.get("runs", [])) >= len(by_key), "best_median"),
            ("held-out file (matched budget)", "heldout_cap_*.json", lambda d: not d.get("list_only") and d.get("record_caps") == caps and len(d.get("runs", [])) >= len(by_key), "best_median_within_cap")):
        path, doc = newest(pattern, accept)
        if doc is None:
            checks.append({"check": label, "result": "no such analysis file found"})
            problems.append(f"{label}: no analysis file to compare with")
            continue
        same_folder = same_best = total = 0
        for entry in doc["runs"]:
            info = entry.get("counted")
            mine = by_key.get((entry["cond"], entry["env"], entry["run"]))
            if not info or not mine:
                continue
            total += 1
            same_folder += info["folder"] == mine["folder"]
            same_best += info.get("best") == mine[field]
        result = f"{path.name}: {total} runs compared, same folder {same_folder}, same best score {same_best}"
        checks.append({"check": label, "file": path.name, "runs_compared": total, "same_folder": same_folder, "same_best": same_best})
        print(f"Check, {label}: {result}")
        if not (total == len(by_key) == same_folder == same_best):
            problems.append(f"{label}: {result}; counted runs in the pack: {len(by_key)}")

    # 3. ECPG prop policies, from the newest ecpg_heldout file
    path, doc = newest("ecpg_heldout_*.json", lambda d: bool(d.get("runs")))
    ecpg_rows = []
    if doc is None:
        problems.append("no ecpg_heldout_*.json in the analysis folder: the ECPG policies are not in the pack")
    else:
        for entry in doc["runs"]:
            code = entry.get("policy_code") or ""
            name = f"run_{entry['run']:02d}__{entry.get('folder')}.py"
            if code.strip():
                target = pack / "ecpg" / "prop_best_policies" / entry["env"]
                target.mkdir(parents=True, exist_ok=True)
                (target / name).write_text(code)
            ecpg_rows.append({"environment": entry["env"], "run": entry["run"], "published_best": entry.get("published"),
                              "folder": entry.get("folder"), "stored_best": entry.get("stored_best"),
                              "rerun_median_seeds_42": (entry.get("evaluation_block") or {}).get("median"),
                              "heldout_median_seeds_100": (entry.get("heldout") or {}).get("median"),
                              "draws_random_numbers": entry.get("uses_random"), "code_versions_generated": entry.get("versions_generated"),
                              "policy_file": name if code.strip() else ""})
        (pack / "ecpg").mkdir(exist_ok=True)
        write_csv(pack / "ecpg" / "prop_runs.csv", ecpg_rows)
        with_code = sum(1 for r in ecpg_rows if r["policy_file"])
        print(f"ECPG prop policies written: {with_code} of {len(ecpg_rows)} runs (from {path.name})")
        checks.append({"check": "ECPG prop policies", "file": path.name, "runs": len(ecpg_rows), "with_code": with_code})
        if with_code != len(ecpg_rows):
            problems.append(f"ECPG: {len(ecpg_rows) - with_code} runs have no policy code in {path.name}")

    # 4. environment
    env_dir = pack / "environment"
    env_dir.mkdir()
    freeze = command([sys.executable, "-m", "pip", "freeze"])
    (env_dir / "pip_freeze.txt").write_text(freeze["stdout"] + "\n")
    git = {name: command(["git", "--no-optional-locks", *cmd], cwd=REPO_ROOT) for name, cmd in (
        ("commit", ["rev-parse", "HEAD"]), ("remote", ["remote", "get-url", "origin"]),
        ("commit_date_subject", ["log", "-1", "--format=%ad %s", "--date=short"]), ("status", ["status", "--short"]))}
    status_lines = git["status"]["stdout"].splitlines()
    ollama = command([args.ollama_bin, "--version"], timeout=30)
    models = model_manifests(Path(args.ollama_models))
    environment = {
        "python": sys.version.split()[0], "python_executable": sys.executable, "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "packages_listed": len(freeze["stdout"].splitlines()),
        "mles_code": {"remote": git["remote"]["stdout"], "commit": git["commit"]["stdout"], "commit_date_subject": git["commit_date_subject"]["stdout"],
                      "tracked_files_changed": [l for l in status_lines if not l.startswith("??")],
                      "untracked_entries": [l[3:] for l in status_lines if l.startswith("??")]},
        "ollama_version": {"stdout": ollama["stdout"], "stderr": ollama["stderr"], "returncode": ollama["returncode"]},
        "ollama_models": models,
    }
    (env_dir / "environment.json").write_text(json.dumps(environment, indent=1))
    print(f"\nPython {environment['python']} ({environment['conda_env'] or 'no conda environment active'}), {environment['packages_listed']} packages listed")
    print(f"MLES code: {environment['mles_code']['remote']} at {environment['mles_code']['commit'][:12]} | tracked files changed: "
          f"{len(environment['mles_code']['tracked_files_changed'])} | untracked entries: {', '.join(environment['mles_code']['untracked_entries']) or 'none'}")
    print(f"Ollama: {ollama['stdout'] or ollama['stderr'] or 'no answer'}")
    for m in models["models"]:
        weights = max(m["layers"], key=lambda l: l.get("size") or 0) if m["layers"] else {}
        print(f"  model {m['model']:<24} manifest {m['manifest_sha256'][:12]} of {m['manifest_modified']} | largest layer "
              f"{str(weights.get('digest'))[:19]} ({(weights.get('size') or 0) / 1e9:.1f} GB, file dated {weights.get('blob_modified')})")
    if not models["models"]:
        print(f"  no model manifest found under {args.ollama_models}")
    if environment["conda_env"] != "llm4ad_mles":
        problems.append(f"the active conda environment is {environment['conda_env']!r}, not 'llm4ad_mles': the package list is not the campaign's")

    # 5. what the campaign folder holds, by kind of file
    sizes = campaign_sizes(root)
    print("\nlogs/campaign by kind of file (largest first):")
    for kind, n, size in sizes[:12]:
        print(f"  {kind:<22}{n:>8} files {size / 1e6:>10.1f} MB")

    # 6. manifest and archives
    files = []
    for path in sorted(p for p in pack.rglob("*") if p.is_file()):
        files.append({"path": str(path.relative_to(pack)), "bytes": path.stat().st_size, "sha256": sha256_of(path)})
    manifest = {"created": stamp, "campaign": str(root), "record_caps": caps, "counting_rule": "completed folders only; when a run number has several, the one that started first counts",
                "completed_run_folders": len(rows), "counted_runs": len(counted_rows), "folders_not_completed": len(not_completed),
                "checks": checks, "problems": problems, "campaign_bytes_by_kind": sizes, "files": files}
    (pack / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    total = sum(f["bytes"] for f in files)
    by_kind = {}
    for f in files:
        key = os.path.basename(f["path"]) if os.path.basename(f["path"]) in BULKY else "everything else"
        by_kind[key] = by_kind.get(key, 0) + f["bytes"]
    print(f"\nPack: {len(files)} files, {mb(total)} (" + ", ".join(f"{k} {mb(v)}" for k, v in sorted(by_kind.items(), key=lambda kv: -kv[1])) + ")")

    for name, keep in (("ecpg_mles_public_pack.tgz", lambda p: True), ("ecpg_mles_public_pack_small.tgz", lambda p: p.name not in BULKY)):
        target, temporary = out_root / name, out_root / (name + ".tmp")
        with tarfile.open(temporary, "w:gz") as tar:
            for path in sorted(p for p in pack.rglob("*") if p.is_file() and keep(p)):
                tar.add(path, arcname=f"ecpg_mles_public_pack/{path.relative_to(pack)}")
        os.replace(temporary, target)
        print(f"Archive: {target}  ({mb(target.stat().st_size)})")

    if problems:
        print("\nCHECK THESE:")
        for line in problems:
            print("  - " + line)
    else:
        print("\nNo problem found.")
    print("PACK COMPLETE")


if __name__ == "__main__":
    main()
