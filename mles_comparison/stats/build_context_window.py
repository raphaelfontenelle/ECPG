#!/usr/bin/env python3
"""Build the tables of the context-window check from the files under checks/ and results/.

Reads   checks/context_window_check_*.json   the request code of the ECPG campaigns, what their job logs print,
                                             the MLES call logs, the largest ECPG prompts in tokens and the
                                             vision requests (overlay/example/mles_ecpg/context_window_check.py)
        checks/prompt_sizes_check_*.json     the size of every prompt file of the 780 published ECPG runs, a
                                             sample of them counted in tokens, the history of the request code
                                             and the default context of the server
                                             (overlay/example/mles_ecpg/prompt_sizes_check.py)
        results/analysis/ecpg_selection_replay_*.json   the score of every published ECPG run
Writes  stats/context_window.md

  python3 stats/build_context_window.py

The newest file of each kind is used. Cohen's d with the pooled standard deviation and the two-sided
Mann-Whitney U test, as in build_tables.py. Needs numpy and scipy.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_tables import cohen_d  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT / "checks"
ANALYSIS = ROOT / "results" / "analysis"
WINDOW, DEFAULT_CODE = 8192, 4096
TYPES = ("initial_policy", "variation", "aggressive_variation", "improve_policy", "fix_errors")
RUN_NAME = re.compile(r"^(?P<env>[A-Za-z]+-v\d+)_(?P<config>.+?)(?:_\d+gen_run\d+)?_(?P<date>\d{8})_(?P<time>\d{6})$")
COMPARED = (("LunarLander-v3", "prop"), ("Pendulum-v1", "prop"))


def newest(folder: Path, pattern: str) -> tuple:
    found = sorted(folder.glob(pattern))
    if not found:
        raise SystemExit(f"No file {pattern} under {folder}")
    return found[-1].name, json.loads(found[-1].read_text())


def cell(folder: str) -> tuple:
    match = RUN_NAME.match(folder)
    return match.group("env"), match.group("config")


def when(stamp: str) -> str:
    return f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} {stamp[9:11]}:{stamp[11:13]}"


def above(hist: dict, env=None, config=None, kind=None, low: int = 0) -> int:
    total = 0
    for key, bins in hist.items():
        e, c, k = key.split("|")
        if (env is None or e == env) and (config is None or c == config) and (kind is None or k == kind):
            total += sum(n for b, n in bins.items() if int(b) >= low)
    return total


def main() -> None:
    name_c, ctx = newest(CHECKS, "context_window_check_*.json")
    name_s, sizes = newest(CHECKS, "prompt_sizes_check_*.json")
    name_r, replay = newest(ANALYSIS, "ecpg_selection_replay_*.json")
    out = ["# ECPG and MLES: the context window of the calls", "",
           f"Built by `stats/build_context_window.py` from `checks/{name_c}`, `checks/{name_s}` and "
           f"`results/analysis/{name_r}`. The two check files were written on the cluster of the campaigns "
           f"(node {ctx['node']}, Ollama {ctx['server_version']}, {ctx['gpu']}); their printed outputs are "
           "`checks/context_window_check_5267.out` and `checks/prompt_sizes_check_5268.out`.", ""]
    say = out.append

    # ------------------------------------------------------------------ 1. request code and frame sampler
    code = {entry["file"]: entry for entry in ctx["code"]["python"]}
    say("## 1. The request code of the ECPG campaigns and the frames it sends")
    say("")
    dates = sorted({code[name]["modified"] for name in ("ollama_wrapper.py", "llm_manager.py", "video_frame_extractor.py", "local_llm_wrapper.py", "config.py")})
    say(f"Lines of the code folder of the campaigns (these five files were last modified on {' and '.join(dates)}):")
    say("")
    say("| File | Line | Text |")
    say("|---|--:|---|")
    wanted = {"ollama_wrapper.py": ("def _call_ollama", "num_ctx", "/api/generate"),
              "llm_manager.py": ("def _extract_keyframes_from_video", "np.linspace", "frames = self._extract_keyframes_from_video"),
              "video_frame_extractor.py": ("start_time =", "end_time =", "def extract_video_frames"),
              "local_llm_wrapper.py": ("extract_video_frames(",),
              "config.py": ("VIDEO_ANALYSIS_LLM", "CODE_GENERATION_LLM", "NUM_FRAMES_PER_VIDEO")}
    for name, needles in wanted.items():
        for number, text in code[name]["lines"]:
            if any(needle in text for needle in needles):
                say(f"| `{name}` | {number} | `{text.replace('|', '¦')}` |")
    say("")
    request_files = [n for n, e in code.items() if any("/api/generate" in t or "/api/chat" in t for _, t in e["lines"])]
    say(f"Files of the folder with a request line: {', '.join(f'`{n}`' for n in request_files)}. Every request is built by "
        "`_call_ollama`, with or without images, and carries the context option. `llm_manager.py` samples the frames over the "
        "whole video (`np.linspace(0, total_frames - 1, num_frames)`); the sampler from 5% to 95% of the duration is in "
        "`video_frame_extractor.py` and is called only from `local_llm_wrapper.py`.")
    say("")
    say("What the text logs of the campaign jobs print about the vision path:")
    say("")
    say("| Line printed by the code | Logs dated 1 December 2025 to 15 May 2026, or inside a run folder | Logs of any other date |")
    say("|---|---|---|")
    logs = ctx["job_log_markers"]
    for key in logs["campaign_period"]["markers"]:
        cells = []
        for group in ("campaign_period", "other_dates"):
            values = logs[group]["markers"][key]
            cells.append(", ".join(f"`{v}` {n:,} times" for v, n in sorted(values.items(), key=lambda kv: -kv[1])) or "never")
        say(f"| `{key}` | {cells[0]} | {cells[1]} |")
    say("")
    say(f"Logs found and read: {logs['campaign_period']['files_found']} and {logs['campaign_period']['files_read']} in the first group, "
        f"{logs['other_dates']['files_found']} and {logs['other_dates']['files_read']} in the second (the first 3 MB of each file).")
    say("")

    # ------------------------------------------------------------------ 2. vision requests
    say("## 2. Vision requests in tokens")
    say("")
    say(f"One request of each environment, sent to `{ctx['vision_calls']['model']}` with the saved prompt text. No video file is kept in the "
        "run folders, so the frames of the run are stand-ins of the render size; the demonstration videos were read. The server "
        "counts the tokens of a request (`prompt_eval_count`).")
    say("")
    say("| Environment | Text alone | 10 frames, render size | 10 frames, width 480 | 20 frames | Whole at 8,192 | Context with no option |")
    say("|---|--:|--:|--:|--:|---|--:|")
    for e in ctx["vision_calls"]["environments"]:
        v = e["variants"]
        whole = all(not m["with 8,192"]["cut"] for m in (x["modes"] for x in v))
        default = v[0]["modes"]["without a context option"]["server_context"]["context_length"]
        counts = [x["modes"]["counted with 16,384"]["tokens"] for x in v]
        say(f"| {e['env']} | {e['text_tokens']:,} | {counts[0]:,} ({v[0]['frame_size'][0]}x{v[0]['frame_size'][1]}) | {counts[1]:,} | {counts[2]:,} | "
            f"{'yes' if whole else 'NO'} | {default:,} |")
    say("")

    # ------------------------------------------------------------------ 3. MLES
    say("## 3. MLES call logs against the window of 16,384")
    say("")
    say("| Condition | Environment | Run folders | Calls | Prompt tokens: median | 99% | Largest | Largest prompt plus answer | Calls at the limit |")
    say("|---|---|--:|--:|--:|--:|--:|--:|--:|")
    for g in ctx["mles"]:
        p = g["prompt_tokens"]
        say(f"| {g['condition']} | {g['environment']} | {g['completed_run_folders']} | {g['calls_with_token_counts']:,} | {p['median']:,.0f} | "
            f"{p['p99']:,} | {p['max']:,} | {g['prompt_plus_answer_max']:,} | {g['calls_at_the_limit']} |")
    say("")
    largest = max(g["prompt_tokens"]["max"] for g in ctx["mles"])
    say(f"The largest MLES prompt has {largest:,} tokens: every MLES prompt would also fit in a window of {WINDOW:,}. "
        "The folder count includes the run that is not counted in the comparison.")
    say("")

    # ------------------------------------------------------------------ 4. ECPG prompts
    edges = sizes["size_class_edges_kB"]
    classes = sizes["size_classes"]
    calls = sizes["token_sample"]["calls"]
    hist, sums = sizes["prompt_bytes_histogram_1kB"], sizes["prompt_plus_answer_bytes_histogram_1kB"]
    total = sum(sum(c.values()) for c in classes.values())
    say("## 4. ECPG code prompts against the window of 8,192")
    say("")
    say(f"Prompt files of the {sizes['runs']['read']} published runs, by size (a file holds a short header and the prompt):")
    say("")
    marks = (14, 20, 24, 28, 50, 100)
    say("| Type | Files | " + " | ".join(f"{m} kB or more" for m in marks) + " |")
    say("|---|--:|" + "--:|" * len(marks))
    for kind in TYPES:
        row = [sum(n for k, n in classes.get(kind, {}).items() if edges[int(k)] >= m) for m in marks]
        say(f"| `{kind}` | {sum(classes.get(kind, {}).values()):,} | " + " | ".join(f"{n:,}" for n in row) + " |")
    say(f"| all | {total:,} | " + " | ".join(f"{sum(n for c in classes.values() for k, n in c.items() if edges[int(k)] >= m):,}" for m in marks) + " |")
    say("")

    def files_between(low: int, high: float, kind=None) -> int:
        return sum(n for t, c in classes.items() if kind in (None, t) for k, n in c.items() if low <= edges[int(k)] < high)

    def counted(low: int, high: float, kind=None) -> list:
        return [c for c in calls if c.get("tokens") and low * 1000 <= c["file_bytes"] < high * 1000 and kind in (None, c["type"])]

    over = sorted((c for c in calls if c.get("tokens") and c["tokens"] > WINDOW), key=lambda c: (c["type"], c["file_bytes"]))
    ratios = sorted(c["body_bytes"] / c["tokens"] for c in calls if c.get("tokens") and c["tokens"] < 16376)
    say(f"Counted in tokens by `{sizes['token_sample']['model']}`: {len(calls)} prompts, chosen at random within size classes of 2 kB from "
        f"12 kB up. Bytes per token: {ratios[0]:.2f} to {ratios[-1]:.2f}, median {ratios[len(ratios) // 2]:.2f} "
        f"({len(ratios)} prompts below the limit of the count, which is 16,384).")
    say("")
    say("| Size of the file | Files | Counted | Above the window | Largest count |")
    say("|---|--:|--:|--:|--:|")
    for label, low, high in (("under 24 kB (classes from 12 kB up)", 12, 24), ("24 to 28 kB", 24, 28), ("28 kB or more", 28, float("inf"))):
        got = counted(low, high)
        say(f"| {label} | {files_between(low, high):,} | {len(got)} | {sum(c['tokens'] > WINDOW for c in got)} | {max(c['tokens'] for c in got):,} |")
    say("")
    rest = {kind: files_between(24, 28, kind) - len(counted(24, 28, kind)) for kind in TYPES}
    got_mid = counted(24, 28, "improve_policy")
    estimate = sum(t["estimate"] for t in sizes["estimates"]["by_type"].values())
    say(f"Every file of 28 kB or more was counted ({files_between(28, float('inf'))} files). Of the files of 24 to 28 kB, "
        f"{sum(rest.values())} were not counted (" + ", ".join(f"{n} `{k}`" for k, n in rest.items() if n) + "); among the "
        f"`improve_policy` prompts counted in that range {sum(c['tokens'] > WINDOW for c in got_mid)} of {len(got_mid)} is above the window. "
        f"Prompts counted above the window: **{len(over)}**. Estimate for all prompts (files of each class times the share of its sample "
        f"that is above): **{estimate:.0f} of {total:,}** ({100 * estimate / total:.3f}%).")
    say("")
    say("| Type | File size | Tokens | Run folder |")
    say("|---|--:|--:|---|")
    for c in over:
        say(f"| `{c['type']}` | {c['file_bytes']:,} | {'16,384 or more' if c['tokens'] >= 16376 else format(c['tokens'], ',')} | `{c['folder']}` |")
    say("")
    by_cell = {}
    for c in over:
        by_cell.setdefault(cell(c["folder"]), set()).add(c["folder"])
    say(f"They belong to {len({c['folder'] for c in over})} runs: " + ", ".join(f"{e} {k} {len(v)}" for (e, k), v in sorted(by_cell.items(), key=lambda kv: (-len(kv[1]), kv[0]))) + ".")
    say("")
    say("The two configurations compared with MLES:")
    say("")
    say("| Configuration | Code prompts | Files of 24 kB or more | of 28 kB or more | Counted among them (tokens) | Prompts found above the window |")
    say("|---|--:|--:|--:|---|--:|")
    for env, config in COMPARED:
        mine = [c for c in calls if cell(c["folder"]) == (env, config) and c.get("tokens")]
        big = [c for c in mine if c["file_bytes"] >= 24000]
        say(f"| {env} {config} | {above(hist, env, config):,} | {above(hist, env, config, low=24)} | {above(hist, env, config, low=28)} | "
            f"{', '.join(format(c['tokens'], ',') for c in sorted(big, key=lambda c: c['tokens'])) or 'none'} | {sum(c['tokens'] > WINDOW for c in mine)} |")
    say("")
    say("Prompt plus saved answer, by the size of the two files together (the saved answer is the cleaned code, so the tokens written by "
        "the model are at least these):")
    say("")
    steps = (25, 28, 33, 45, 100, 300)
    say("| | Calls | " + " | ".join(f"{s} kB or more" for s in steps) + " |")
    say("|---|--:|" + "--:|" * len(steps))
    say(f"| all code calls | {above(sums):,} | " + " | ".join(f"{above(sums, low=s):,} ({100 * above(sums, low=s) / above(sums):.2f}%)" for s in steps) + " |")
    for env, config in COMPARED:
        say(f"| {env} {config} | {above(sums, env, config):,} | " + " | ".join(f"{above(sums, env, config, low=s):,}" for s in steps) + " |")
    say("")
    say(f"At the median of {ratios[len(ratios) // 2]:.2f} bytes per token, {WINDOW:,} tokens are about 32 kB; at the smallest and largest "
        f"ratios seen, {WINDOW * ratios[0] / 1000:.0f} and {WINDOW * ratios[-1] / 1000:.0f} kB.")
    say("")
    campaign = [log for log in ctx["server_logs"] if log["cut_lines"]]
    say(f"Model-server logs of the ECPG campaigns kept on disk: {len(ctx['server_logs'])}, of which "
        f"{sum(log['bytes'] > 50000 for log in ctx['server_logs'])} hold more than 50 kB. Lines that report a cut prompt: "
        f"{sum(log['cut_lines'] for log in ctx['server_logs'])}" + (f" (`{campaign[0]['cut_examples'][0]}`)." if campaign else "."))
    say("")

    # ------------------------------------------------------------------ 5. default
    say("## 5. Context the server gives when the request sets none")
    say("")
    say("| Model | Context | Unloaded first |")
    say("|---|--:|---|")
    for model, d in sizes["default_context"].items():
        say(f"| `{model}` | {d['server_context']['context_length']:,} | {'yes' if d['unloaded_before'] else 'no'} |")
    say("")
    variables = ", ".join(f"`{k}`" for k in sizes["environment"]["variables"]) or "none"
    say(f"`OLLAMA_*` variables of the job: {variables}. Shell start-up files read: "
        + ", ".join(f"`{f['file']}` ({len(f['lines'])} lines that mention Ollama)" for f in sizes["environment"]["files"]) + ".")
    say("")

    # ------------------------------------------------------------------ 6. early runs
    early = sizes["runs"]["before_the_option"]
    say("## 6. Published runs older than the context option")
    say("")
    say("History of `ollama_wrapper.py` in the repository of the campaign code (newest first):")
    say("")
    for line in sizes["request_code"]["git"][:3]:
        say(f"- `{line}`")
    say("")
    months = ", ".join(f"{m[:4]}-{m[4:]} {n}" for m, n in sorted(sizes["runs"]["by_month"].items()))
    say(f"First prompt of the {sizes['runs']['read']} published runs, by month: {months}. Runs whose first prompt is earlier than "
        f"17 December 2025: {len(early)}.")
    say("")
    shares = {}
    for c in calls:
        if c.get("tokens"):
            shares.setdefault((c["type"], c["class"]), []).append(c["tokens"] > DEFAULT_CODE)
    say(f"| Run folder | First prompt | Last prompt | Prompt files | Prompts of 12 kB or more | Estimated above {DEFAULT_CODE:,} tokens | Published score |")
    say("|---|---|---|--:|--:|--:|--:|")
    scores = {(g["env"], g["config"]): [(item[0], item[1]) for item in g["used_folders"]] for g in replay["groups"]}
    early_names = {r["folder"] for r in early}
    for r in early:
        mine = sizes["run_classes"][r["folder"]]
        big = sum(n for c in mine.values() for n in c.values())
        est = sum(n * (sum(shares[(kind, int(k))]) / len(shares[(kind, int(k))]) if (kind, int(k)) in shares else 1.0)
                  for kind, c in mine.items() for k, n in c.items())
        score = dict(scores[(r["env"], r["config"])])[r["folder"]]
        say(f"| `{r['folder']}` | {when(r['first'])} | {when(r['last'])} | {r['prompts']:,} | {big} | {est:.1f} | {score:.2f} |")
    say("")
    say(f"The estimate takes, for each size class of 2 kB from 12 kB up, the share of the token sample that is above {DEFAULT_CODE:,} "
        f"tokens; prompts under 12 kB are below it (at the smallest ratio seen, 12 kB are {12000 / ratios[0]:,.0f} tokens).")
    say("")
    say(f"Calls of the four cells by the size of prompt plus saved answer ({DEFAULT_CODE:,} tokens are about 16 kB at the median ratio):")
    say("")
    say("| Cell (30 runs) | Code calls | Largest prompt plus answer | 13 kB or more | 16 kB or more | 22 kB or more |")
    say("|---|--:|--:|--:|--:|--:|")
    for env, config in sorted({(r["env"], r["config"]) for r in early}):
        n = above(sums, env, config)
        top = max(t["largest_sum"] for t in ctx["ecpg"]["groups"][f"{env}|{config}"]["types"].values())
        say(f"| {env} {config} | {n:,} | {top:,} bytes | " + " | ".join(f"{above(sums, env, config, low=s):,} ({100 * above(sums, env, config, low=s) / n:.1f}%)" for s in (13, 16, 22)) + " |")
    say("")
    say("The contrasts of the ablation that use these cells, with the 30 published runs and without the early run "
        "(positive d: the feature helps):")
    say("")
    say("| Environment | Contrast | d, 30 runs | p | d, without the early run | p |")
    say("|---|---|--:|--:|--:|--:|")
    for env in sorted({r["env"] for r in early}):
        for label, with_feature, without in (("video analysis: prop against ab3", "prop", "ab3"), ("refinement: BL2 against BL", "BL2", "BL")):
            a = [s for _, s in scores[(env, with_feature)]]
            b_all = scores[(env, without)]
            b, b_late = [s for _, s in b_all], [s for f, s in b_all if f not in early_names]
            assert len(a) == len(b) == 30 and len(b_late) == 29, (env, label)
            p1 = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
            p2 = stats.mannwhitneyu(a, b_late, alternative="two-sided").pvalue
            say(f"| {env} | {label} | {cohen_d(a, b):+.3f} | {p1:.2g} | {cohen_d(a, b_late):+.3f} | {p2:.2g} |")
    say("")
    target = ROOT / "stats" / "context_window.md"
    target.write_text("\n".join(out) + "\n")
    print(f"written: {target} ({len(out)} lines)")


if __name__ == "__main__":
    main()
