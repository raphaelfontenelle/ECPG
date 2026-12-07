#!/usr/bin/env python3
"""How many prompts of the published ECPG runs exceed the context window of the code calls (8,192 tokens),
and which published runs were made before the context option was added to the requests.

Why: context_window_check.py counted only the largest prompts of each environment and found some above the
window. This script measures how many there are, and looks at the published runs whose folders are dated
before 17 December 2025, the day the option was added.

Parts:
  1. the request code: the files ollama_wrapper* of the ECPG code folder, their dates, and where they set a context;
  2. where a default context could come from: the OLLAMA_* variables of this job and the lines that mention
     OLLAMA in the shell start-up files (a value whose name looks like a key or a token is masked);
  3. the published runs by the time of their first prompt, and the folder outputs_bug_context;
  4. the size in bytes of every prompt file of the published runs (the histograms go to the JSON file);
  5. (GPU) a sample of code prompts of every size class (6 per class, 12 from 24 to 50 kB), counted in tokens by
     the code model, and from it the estimated number of prompts above the window;
  6. (GPU) the context the server gives each model when the request sets none.

It reads files and writes one JSON file under logs/campaign/analysis. It changes nothing else.

  python example/mles_ecpg/prompt_sizes_check.py [--ollama-url http://127.0.0.1:PORT]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import pwd
import random
import re
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPT_NAME = re.compile(r"^(?P<stamp>\d{8}_\d{6})_(?:\d+_)?(?:gen\d+_pop\d+_(?:iter\d+_)?)?(?P<type>.+)_prompt\.txt$")
RUN_NAME = re.compile(r"^(?P<env>[A-Za-z]+-v\d+)_(?P<config>.+?)(?:_\d+gen_run\d+)?_(?P<date>\d{8})_(?P<time>\d{6})$")
CODE_TYPES = ("initial_policy", "variation", "aggressive_variation", "improve_policy", "fix_errors")
ECPG_CTX, COUNT_CTX = 8192, 16384
CODE_MODEL, VISION_MODEL = "qwen3-coder:30b", "qwen3-vl:8b"
OPTION_DAY = "20251217"                       # the day the context option was added (lab record, section 25)
RULE = "=" * 80
KB = 1000
EDGES = [0, 8, 10, 12] + list(range(14, 52, 2)) + [64, 100]      # size classes of a prompt file, in kB (last one: 100 or more)
FIRST_SAMPLED = 3                              # classes from 12 kB up are sampled
PER_CLASS = 6
SECRET = re.compile(r"KEY|TOKEN|SECRET|PASS", re.I)


def say(text: str = "") -> None:
    print(text, flush=True)


def size_class(size: int) -> int:
    k = 0
    for i, edge in enumerate(EDGES):
        if size >= edge * KB:
            k = i
    return k


def class_label(k: int) -> str:
    return f"{EDGES[k]} to {EDGES[k + 1]} kB" if k + 1 < len(EDGES) else f"{EDGES[k]} kB or more"


def body_of(path: Path) -> str:
    """Text of a saved prompt without the header the ECPG code puts in front of it."""
    lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
    rules = [i for i, line in enumerate(lines[:12]) if line.strip() == RULE]
    if len(rules) >= 2:
        rest = lines[rules[1] + 1:]
        if rest and not rest[0].strip():
            rest = rest[1:]
        return "\n".join(rest)
    return "\n".join(lines)


def minute(stamp: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(stamp))


# --------------------------------------------------------------------------- 1. the request code
def request_code(eureka: Path) -> dict:
    out = {"folder": str(eureka), "files": [], "git": None}
    if not eureka.is_dir():
        out["problem"] = "folder not found"
        return out
    for path in sorted(eureka.glob("ollama_wrapper*")):
        if not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
        except OSError as error:
            out["files"].append({"file": path.name, "problem": str(error)})
            continue
        out["files"].append({"file": path.name, "bytes": path.stat().st_size, "modified": minute(path.stat().st_mtime), "lines": len(lines),
                             "context_lines": [(n + 1, line.strip()[:120]) for n, line in enumerate(lines) if "num_ctx" in line][:8],
                             "request_lines": [n + 1 for n, line in enumerate(lines) if "/api/generate" in line or "/api/chat" in line][:8]})
    if (eureka / ".git").exists():
        try:
            got = subprocess.run(["git", "-C", str(eureka), "log", "--date=iso", "--format=%h %ad %s", "-n", "20", "--", "ollama_wrapper.py"],
                                 capture_output=True, text=True, timeout=60)
            out["git"] = [line[:160] for line in got.stdout.strip().split("\n") if line] or f"no commit touches the file ({got.stderr.strip()[:120]})"
        except Exception as error:  # noqa: BLE001
            out["git"] = f"not read ({type(error).__name__})"
    return out


# --------------------------------------------------------------------------- 2. where a default could come from
def masked(name: str, value: str) -> str:
    return "<masked>" if SECRET.search(name) else value[:200]


def environment() -> dict:
    out = {"variables": {k: masked(k, v) for k, v in sorted(os.environ.items()) if "OLLAMA" in k.upper()}, "files": []}
    homes = []
    for home in (os.environ.get("HOME"), pwd.getpwuid(os.getuid()).pw_dir, "/mnt/share/raphael"):
        if home and home not in homes:
            homes.append(home)
    for home in homes:
        for name in (".bashrc", ".bash_profile", ".bash_login", ".profile", ".bash_aliases", ".zshrc"):
            path = Path(home) / name
            try:
                if not path.is_file():
                    continue
                hits = []
                for n, line in enumerate(path.read_text(encoding="utf-8", errors="replace").split("\n")):
                    if "ollama" in line.lower():
                        text = line.strip()
                        if SECRET.search(text):
                            text = text.split("=", 1)[0] + "=<masked>"
                        hits.append((n + 1, text[:200]))
                out["files"].append({"file": str(path), "modified": minute(path.stat().st_mtime), "lines": hits})
            except OSError:
                continue
    return out


# --------------------------------------------------------------------------- 3 and 4. the published runs
def scan_run(job: tuple) -> dict:
    outputs, env, config, name = job
    folder = Path(outputs) / name / "prompts"
    row = {"env": env, "config": config, "folder": name, "problem": None, "first": None, "last": None, "prompts": 0,
           "hist": {}, "sum_hist": {}, "classes": {}, "candidates": {}}
    sizes = {}
    try:
        for entry in os.scandir(folder):
            if entry.name.endswith(("_prompt.txt", "_response.txt")):
                try:
                    sizes[entry.name] = entry.stat(follow_symlinks=False).st_size
                except OSError:
                    pass
    except OSError as error:
        row["problem"] = f"{type(error).__name__}"
        return row
    rng = random.Random(name)
    for name_, size in sizes.items():
        if not name_.endswith("_prompt.txt"):
            continue
        match = PROMPT_NAME.match(name_)
        if not match:
            continue
        stamp, kind = match.group("stamp"), match.group("type")
        row["prompts"] += 1
        row["first"] = stamp if row["first"] is None or stamp < row["first"] else row["first"]
        row["last"] = stamp if row["last"] is None or stamp > row["last"] else row["last"]
        if kind not in CODE_TYPES:
            continue
        answer = sizes.get(name_[:-len("_prompt.txt")] + "_response.txt", 0)
        h = row["hist"].setdefault(kind, {})
        h[min(size // KB, 300)] = h.get(min(size // KB, 300), 0) + 1
        s = row["sum_hist"].setdefault(kind, {})
        s[min((size + answer) // KB, 300)] = s.get(min((size + answer) // KB, 300), 0) + 1
        k = size_class(size)
        c = row["classes"].setdefault(kind, {})
        c[k] = c.get(k, 0) + 1
        if k >= FIRST_SAMPLED:                      # keep up to three files of the class, chosen at random
            kept = row["candidates"].setdefault(f"{kind}|{k}", [])
            if len(kept) < 3:
                kept.append((size, name_))
            elif rng.random() < 3 / c[k]:
                kept[rng.randrange(3)] = (size, name_)
    return row


def bug_context_folder(eureka: Path) -> dict:
    folder = eureka / "outputs_bug_context"
    out = {"folder": str(folder), "found": folder.is_dir(), "groups": {}, "other_names": 0}
    if not out["found"]:
        return out
    for entry in os.scandir(folder):
        if not entry.is_dir():
            continue
        match = RUN_NAME.match(entry.name)
        if not match:
            out["other_names"] += 1
            continue
        g = out["groups"].setdefault(f"{match.group('env')} {match.group('config')}", {"folders": 0, "first": None, "last": None})
        g["folders"] += 1
        date = match.group("date")
        g["first"] = date if g["first"] is None or date < g["first"] else g["first"]
        g["last"] = date if g["last"] is None or date > g["last"] else g["last"]
    return out


# --------------------------------------------------------------------------- model server
class Server:
    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.counter = 0

    def get(self, path: str, timeout: int = 30):
        with urllib.request.urlopen(self.url + path, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def post(self, path: str, payload: dict, timeout: int = 1800) -> tuple:
        request = urllib.request.Request(self.url + path, data=json.dumps(payload).encode("utf-8"),
                                         headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8")), None
        except urllib.error.HTTPError as error:
            return None, f"HTTP {error.code}: {error.read().decode('utf-8', 'replace')[:300]}"
        except Exception as error:  # noqa: BLE001
            return None, f"{type(error).__name__}: {error}"[:300]

    def count(self, model: str, text: str, num_ctx: int | None = None) -> dict:
        """Tokens of one prompt as the server counts them; num_ctx None = no context option in the request."""
        self.counter += 1
        payload = {"model": model, "prompt": f"[count {self.counter:06d} {time.time():.3f}]\n{text}", "stream": False,
                   "options": {"num_predict": 1}}
        if num_ctx:
            payload["options"]["num_ctx"] = num_ctx
        data, error = self.post("/api/generate", payload)
        return {"tokens": (data or {}).get("prompt_eval_count"), "error": error}

    def loaded(self, model: str) -> dict | None:
        try:
            for entry in self.get("/api/ps").get("models", []):
                if entry.get("name") == model or entry.get("model") == model:
                    return {k: entry.get(k) for k in ("name", "size", "size_vram", "context_length") if k in entry}
        except Exception as error:  # noqa: BLE001
            return {"problem": f"{type(error).__name__}: {error}"[:200]}
        return None

    def unload(self, model: str) -> bool:
        self.post("/api/generate", {"model": model, "keep_alive": 0}, timeout=120)
        for _ in range(60):
            if self.loaded(model) is None:
                return True
            time.sleep(1)
        return False


# --------------------------------------------------------------------------- 5. the token sample
def token_sample(server: Server, outputs: str, rows: list, totals: dict) -> dict:
    rng = random.Random(20261207)
    pool = {}
    for row in rows:
        for key, kept in row["candidates"].items():
            pool.setdefault(key, []).extend((size, row["folder"], name) for size, name in kept)
    out = {"model": CODE_MODEL, "count_context": COUNT_CTX, "per_class": PER_CLASS, "classes": {}, "calls": []}
    overhead = server.count(CODE_MODEL, "x", num_ctx=COUNT_CTX)
    out["tokens_of_a_one_letter_prompt"] = overhead["tokens"]
    for kind in CODE_TYPES:
        for k in range(FIRST_SAMPLED, len(EDGES)):
            files = totals.get(kind, {}).get(k, 0)
            if not files:
                continue
            wanted = 2 * PER_CLASS if 24 <= EDGES[k] < 50 else PER_CLASS      # more where prompts cross the window
            chosen = rng.sample(sorted(pool.get(f"{kind}|{k}", [])), min(wanted, len(pool.get(f"{kind}|{k}", []))))
            cell = {"files": files, "sampled": 0, "over": 0, "at_the_count_limit": 0, "tokens": []}
            for size, folder, name in chosen:
                try:
                    text = body_of(Path(outputs) / folder / "prompts" / name)
                except OSError as error:
                    out["calls"].append({"type": kind, "folder": folder, "file": name, "problem": type(error).__name__})
                    continue
                got = server.count(CODE_MODEL, text, num_ctx=COUNT_CTX)
                out["calls"].append({"type": kind, "class": k, "folder": folder, "file": name, "file_bytes": size,
                                     "body_bytes": len(text.encode("utf-8")), "tokens": got["tokens"], "error": got["error"]})
                if got["tokens"] is None:
                    continue
                cell["sampled"] += 1
                cell["over"] += got["tokens"] > ECPG_CTX
                cell["at_the_count_limit"] += got["tokens"] >= COUNT_CTX - 8
                cell["tokens"].append(got["tokens"])
            out["classes"][f"{kind}|{k}"] = cell
    server.unload(CODE_MODEL)
    return out


def estimates(sample: dict, rows: list, totals: dict) -> dict:
    """Prompts above the window, from the files of each size class and the share of its sample that is above."""
    share = {key: (cell["over"] / cell["sampled"] if cell["sampled"] else None) for key, cell in sample["classes"].items()}
    out = {"by_type": {}, "by_environment": {}, "by_configuration": {}, "runs": {"certain": 0, "possible": 0, "of": 0}}
    for kind in CODE_TYPES:
        t = {"files": sum(totals.get(kind, {}).values()), "estimate": 0.0, "in_classes_all_above": 0, "in_mixed_classes": 0, "in_classes_not_sampled": 0}
        for k, files in totals.get(kind, {}).items():
            s = share.get(f"{kind}|{k}") if k >= FIRST_SAMPLED else 0.0
            if s is None:
                t["in_classes_not_sampled"] += files
            else:
                t["estimate"] += files * s
                t["in_classes_all_above"] += files if s == 1 else 0
                t["in_mixed_classes"] += files if 0 < s < 1 else 0
        out["by_type"][kind] = t
    for row in rows:
        if row["problem"]:
            continue
        out["runs"]["of"] += 1
        estimate, certain, possible = 0.0, False, False
        for kind, classes in row["classes"].items():
            for k, files in classes.items():
                s = share.get(f"{kind}|{k}") if k >= FIRST_SAMPLED else 0.0
                if s:
                    estimate += files * s
                    possible = True
                    certain = certain or s == 1
        out["runs"]["certain"] += certain
        out["runs"]["possible"] += possible
        for name, key in (("by_environment", row["env"]), ("by_configuration", f"{row['env']} {row['config']}")):
            e = out[name].setdefault(key, {"runs": 0, "code_prompts": 0, "estimate": 0.0, "runs_certain": 0, "runs_possible": 0})
            e["runs"] += 1
            e["code_prompts"] += sum(sum(c.values()) for c in row["classes"].values())
            e["estimate"] += estimate
            e["runs_certain"] += certain
            e["runs_possible"] += possible
    return out


# --------------------------------------------------------------------------- 6. the default context
def default_context(server: Server) -> dict:
    out = {}
    for model in (CODE_MODEL, VISION_MODEL):
        gone = server.unload(model)
        got = server.count(model, "hello")
        out[model] = {"unloaded_before": gone, "error": got["error"], "server_context": server.loaded(model)}
        server.unload(model)
    return out


# --------------------------------------------------------------------------- report
def report(doc: dict) -> None:
    bar = "=" * 100
    say(bar)
    say(f"PROMPT SIZES OF THE PUBLISHED ECPG RUNS   {doc['written']}   node {doc['node']}")
    say(bar)

    code = doc["request_code"]
    say(f"\n1. THE REQUEST CODE ({code['folder']})")
    for f in code["files"]:
        if "problem" in f:
            say(f"  {f['file']}: {f['problem']}")
            continue
        where = ", ".join(f"line {n}: {text}" for n, text in f["context_lines"]) or "no line sets a context"
        say(f"  {f['file']:<34} {f['bytes']:>8,} bytes, {f['lines']:>5,} lines, modified {f['modified']}; requests at lines {f['request_lines'] or 'none'}; {where}")
    if code.get("git") is not None:
        say("  git history of ollama_wrapper.py:")
        for line in (code["git"] if isinstance(code["git"], list) else [code["git"]]):
            say(f"      {line}")
    else:
        say("  the code folder is not a git repository")

    env = doc["environment"]
    say("\n2. WHERE A DEFAULT CONTEXT COULD COME FROM")
    say("  OLLAMA_* variables of this job: " + (", ".join(f"{k}={v}" for k, v in env["variables"].items()) or "none"))
    for f in env["files"]:
        say(f"  {f['file']} (modified {f['modified']}): " + ("no line mentions ollama" if not f["lines"] else ""))
        for n, text in f["lines"]:
            say(f"      {n}: {text}")

    runs = doc["runs"]
    say(f"\n3. THE PUBLISHED RUNS BY THE TIME OF THEIR FIRST PROMPT ({runs['read']} of {runs['listed']} folders read)")
    say("  month of the first prompt: " + ", ".join(f"{m} {n}" for m, n in sorted(runs["by_month"].items())))
    say(f"  runs whose first prompt is earlier than {OPTION_DAY[:4]}-{OPTION_DAY[4:6]}-{OPTION_DAY[6:]}: {len(runs['before_the_option'])}")
    for r in runs["before_the_option"]:
        say(f"      {r['folder']:<44} first prompt {r['first']}, last prompt {r['last']}, {r['prompts']:,} prompt files")
    bug = doc["bug_context"]
    if not bug["found"]:
        say(f"  {bug['folder']}: not found")
    else:
        say(f"  {bug['folder']}: {sum(g['folders'] for g in bug['groups'].values())} run folders ({bug['other_names']} other names)")
        for name, g in sorted(bug["groups"].items()):
            say(f"      {name:<28} {g['folders']:>3} folders, dated {g['first']} to {g['last']}")

    say("\n4. PROMPT FILES BY SIZE (all published runs; a file holds a short header and the prompt)")
    header = "  type                      files  " + "".join(f"{'>=' + str(EDGES[k]) + 'kB':>9}" for k in (2, 4, 6, 8, 11, 14, 17, 22, 23, 24))
    say(header)
    for kind in CODE_TYPES:
        classes = doc["size_classes"].get(kind, {})
        total = sum(classes.values())
        cells = "".join(f"{sum(n for k2, n in classes.items() if int(k2) >= k):>9,}" for k in (2, 4, 6, 8, 11, 14, 17, 22, 23, 24))
        say(f"  {kind:<22} {total:>9,}  {cells}")

    sample = doc.get("token_sample")
    if not sample:
        say("\n5. TOKEN SAMPLE: not made (" + str(doc.get("token_sample_problem", "no model server")) + ")")
    else:
        say(f"\n5. TOKEN SAMPLE ({sample['model']}; up to {sample['per_class']} prompts of each size class, {2 * sample['per_class']} from 24 to 50 kB; window {ECPG_CTX:,}; "
            f"a one-letter prompt counts {sample['tokens_of_a_one_letter_prompt']} tokens)")
        say("  type                  size class          files  sampled  above the window  tokens of the sample")
        for kind in CODE_TYPES:
            for k in range(FIRST_SAMPLED, len(EDGES)):
                cell = sample["classes"].get(f"{kind}|{k}")
                if cell:
                    say(f"  {kind:<21} {class_label(k):<16} {cell['files']:>8,} {cell['sampled']:>8} {cell['over']:>17}  "
                        + ", ".join(f"{t:,}" for t in sorted(cell["tokens"])) + ("  (some at the limit of the count)" if cell["at_the_count_limit"] else ""))
        ratios = sorted(c["body_bytes"] / c["tokens"] for c in sample["calls"] if c.get("tokens") and c["tokens"] < COUNT_CTX - 8)
        if ratios:
            say(f"  bytes per token in the sample: smallest {ratios[0]:.2f}, median {ratios[len(ratios) // 2]:.2f}, largest {ratios[-1]:.2f} ({len(ratios)} prompts below the limit of the count)")
        est = doc["estimates"]
        say("  Estimated prompts above the window (files of each class times the share of its sample that is above):")
        for kind in CODE_TYPES:
            t = est["by_type"][kind]
            say(f"      {kind:<22} {t['estimate']:>10,.0f} of {t['files']:>9,} ({100 * t['estimate'] / t['files'] if t['files'] else 0:.2f}%); "
                f"{t['in_classes_all_above']:,} in classes where the whole sample is above, {t['in_mixed_classes']:,} in mixed classes")
        all_files = sum(t["files"] for t in est["by_type"].values())
        all_over = sum(t["estimate"] for t in est["by_type"].values())
        say(f"      all code prompts       {all_over:>10,.0f} of {all_files:>9,} ({100 * all_over / all_files if all_files else 0:.2f}%)")
        for name, e in sorted(est["by_environment"].items()):
            say(f"      {name:<22} {e['estimate']:>10,.0f} of {e['code_prompts']:>9,} ({100 * e['estimate'] / e['code_prompts'] if e['code_prompts'] else 0:.2f}%); "
                f"runs with at least one: {e['runs_certain']} to {e['runs_possible']} of {e['runs']}")
        r = est["runs"]
        say(f"      runs with at least one prompt above the window: {r['certain']} (in a class all above) to {r['possible']} (in a class partly above) of {r['of']}")
        say("      (per configuration: in the JSON file)")

    say("\n6. CONTEXT THE SERVER GIVES WHEN THE REQUEST SETS NONE")
    if not doc.get("default_context"):
        say("  not measured (" + str(doc.get("default_context_problem", "no model server")) + ")")
    else:
        say(f"  server version {doc.get('server_version')}, GPU {doc.get('gpu')}")
        for model, d in doc["default_context"].items():
            say(f"  {model:<18} {d['server_context']}" + ("" if d["unloaded_before"] else "  (the model could not be unloaded first)") + (f"  error: {d['error']}" if d["error"] else ""))
    say(f"\nWritten: {doc['output']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", default=str(ROOT), help="the MLES folder (default: the one that holds this script)")
    parser.add_argument("--eureka", default="/mnt/share/raphael/EUREKA", help="the folder of the ECPG code that ran")
    parser.add_argument("--outputs", default=None, help="the ECPG run folders (default: the one named in the selection replay)")
    parser.add_argument("--ollama-url", default=None, help="model server for parts 5 and 6")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    analysis = Path(args.root) / "logs" / "campaign" / "analysis"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    doc = {"written": stamp, "node": platform.node(), "python": platform.python_version(), "size_class_edges_kB": EDGES,
           "request_code": request_code(Path(args.eureka)), "environment": environment(), "bug_context": bug_context_folder(Path(args.eureka))}
    target = analysis / f"prompt_sizes_check_{stamp}.json"
    doc["output"] = str(target)

    replays = sorted(analysis.glob("ecpg_selection_replay_*.json"))
    if not replays:
        raise SystemExit(f"No ecpg_selection_replay_*.json under {analysis}.")
    replay = json.loads(replays[-1].read_text())
    outputs = args.outputs or replay.get("outputs")
    jobs = [(outputs, g["env"], g["config"], item[0]) for g in replay["groups"] for item in g["used_folders"]]
    say(f"Reading the prompt folders of {len(jobs)} published ECPG runs under {outputs} ...")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(scan_run, jobs))
    good = [r for r in rows if r["problem"] is None]
    by_month, totals, hist, sum_hist = {}, {}, {}, {}
    for r in good:
        if r["first"]:
            by_month[r["first"][:6]] = by_month.get(r["first"][:6], 0) + 1
        for kind, classes in r["classes"].items():
            for k, n in classes.items():
                totals.setdefault(kind, {})[k] = totals.setdefault(kind, {}).get(k, 0) + n
        for source, into in ((r["hist"], hist), (r["sum_hist"], sum_hist)):
            for kind, h in source.items():
                g = into.setdefault(f"{r['env']}|{r['config']}|{kind}", {})
                for b, n in h.items():
                    g[b] = g.get(b, 0) + n
    doc["runs"] = {"replay_file": replays[-1].name, "outputs": outputs, "listed": len(jobs), "read": len(good), "by_month": by_month,
                   "problems": [(r["folder"], r["problem"]) for r in rows if r["problem"]],
                   "before_the_option": sorted(({k: r[k] for k in ("env", "config", "folder", "first", "last", "prompts")}
                                                for r in good if r["first"] and r["first"][:8] < OPTION_DAY), key=lambda r: r["first"]),
                   "first_and_last_prompt": {r["folder"]: [r["first"], r["last"], r["prompts"]] for r in good}}
    doc["size_classes"] = {kind: {str(k): n for k, n in sorted(classes.items())} for kind, classes in totals.items()}
    doc["prompt_bytes_histogram_1kB"] = {key: {str(b): n for b, n in sorted(h.items())} for key, h in sorted(hist.items())}
    doc["prompt_plus_answer_bytes_histogram_1kB"] = {key: {str(b): n for b, n in sorted(h.items())} for key, h in sorted(sum_hist.items())}
    doc["run_classes"] = {r["folder"]: {kind: {str(k): n for k, n in sorted(c.items()) if k >= FIRST_SAMPLED} for kind, c in r["classes"].items()} for r in good}
    target.write_text(json.dumps(doc, indent=1) + "\n")          # parts 1 to 4 are on disk before the model is used

    if args.ollama_url:
        server = Server(args.ollama_url)
        try:
            doc["server_version"] = server.get("/api/version").get("version")
            doc["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                        capture_output=True, text=True, timeout=30).stdout.strip().replace("\n", "; ")
        except Exception as error:  # noqa: BLE001
            doc["server_version"] = doc.get("server_version") or f"not reachable: {type(error).__name__}"
        say(f"Counting a sample of code prompts with {CODE_MODEL} ...")
        try:
            doc["token_sample"] = token_sample(server, outputs, good, totals)
            doc["estimates"] = estimates(doc["token_sample"], good, totals)
        except Exception as error:  # noqa: BLE001  (parts 1 to 4 must still be written)
            doc.pop("token_sample", None)
            doc["token_sample_problem"] = f"{type(error).__name__}: {error}"[:300]
        say("Reading the context the server gives without an option ...")
        try:
            doc["default_context"] = default_context(server)
        except Exception as error:  # noqa: BLE001
            doc["default_context_problem"] = f"{type(error).__name__}: {error}"[:300]
        target.write_text(json.dumps(doc, indent=1) + "\n")
    report(doc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
