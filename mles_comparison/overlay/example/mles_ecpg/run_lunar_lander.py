#!/usr/bin/env python3
"""Launch one MLES run on LunarLander-v3 under the ECPG evaluation protocol.

Every run writes, under its own log directory:
  run_meta.json      configuration and start time (written before the search starts)
  evaluations.jsonl  one line per evaluated program: 21 raw returns, median, seeds, time
  programs/          every distinct program evaluated, named by its SHA-1
  run_done.json      elapsed time and final status (written at the end)
plus the MLES profiler output.

Usage (from the MLES repository root, inside the llm4ad_mles environment):
  python3 example/mles_ecpg/run_lunar_lander.py --run 1 --ollama-url http://localhost:11434
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from llm4ad.method.mles import MLES, MLESProfiler                      # noqa: E402
from llm4ad.task.machine_learning.lunar_lander_ecpg import (          # noqa: E402
    LunarLanderECPGEvaluation, heldout_seeds, thesis_seeds)
from llm4ad.tools.llm.local_ollama import LocalOllamaLLM              # noqa: E402

# ECPG reference for LunarLander-v3 (ablation regime): 20 generations x 18 individuals
# x up to 2 evaluated versions = at most 720 LLM calls per run.
DEFAULT_SAMPLES = 720


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=int, required=True, help="run index, 1..N")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    p.add_argument("--model", default="qwen3-coder:30b")
    p.add_argument("--num-ctx", type=int, default=16384)
    p.add_argument("--samples", type=int, default=DEFAULT_SAMPLES, help="max_sample_nums (LLM call budget)")
    p.add_argument("--pop-size", type=int, default=16)
    p.add_argument("--samplers", type=int, default=4)
    p.add_argument("--evaluators", type=int, default=4)
    p.add_argument("--operators", default="e1,e2,m1_M,m2_M",
                   help="MLES: e1,e2,m1_M,m2_M   EoH baseline: e1,e2,m1,m2")
    p.add_argument("--seed-path", default=None, help="warm-start population JSON; omit for cold start")
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--log-root", default="logs/mles_ecpg/LunarLander-v3")
    p.add_argument("--tag", default="", help="free label stored in run_meta.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_dir = REPO_ROOT / args.log_root / f"run_{args.run:02d}_{stamp}"
    log_dir.mkdir(parents=True, exist_ok=False)

    meta = {
        "environment": "LunarLander-v3",
        "run": args.run,
        "started": stamp,
        "tag": args.tag,
        "llm": {"model": args.model, "base_url": args.ollama_url, "num_ctx": args.num_ctx},
        "search": {"max_sample_nums": args.samples, "pop_size": args.pop_size,
                   "num_samplers": args.samplers, "num_evaluators": args.evaluators,
                   "operators": args.operators.split(","), "seed_path": args.seed_path},
        "protocol": {"fitness": "median of 21 episode returns", "seeds": list(thesis_seeds().values()),
                     "heldout_seeds": list(heldout_seeds().values()), "max_steps": args.max_steps},
    }
    (log_dir / "run_meta.json").write_text(json.dumps(meta, indent=1))

    llm = LocalOllamaLLM(args.model, base_url=args.ollama_url, num_ctx=args.num_ctx)
    task = LunarLanderECPGEvaluation(
        whocall="mles", run_mode="Training", max_steps=args.max_steps,
        instance_set=thesis_seeds(), ins_to_be_solve_set=heldout_seeds(),
        records_path=str(log_dir / "evaluations.jsonl"),
        programs_dir=str(log_dir / "programs"),
    )
    method = MLES(
        llm=llm,
        profiler=MLESProfiler(log_dir=str(log_dir), log_style="complex", run_mode="Training",
                              using_algo_designed_path=""),
        evaluation=task,
        max_sample_nums=args.samples, max_generations=None, pop_size=args.pop_size,
        num_samplers=args.samplers, num_evaluators=args.evaluators, debug_mode=False,
        operators=tuple(args.operators.split(",")),
        seed_path=args.seed_path or "",
    )

    started = time.time()
    status = "completed"
    try:
        print(f"[run {args.run:02d}] MLES on LunarLander-v3, logs in {log_dir}", flush=True)
        method.run()
    except Exception as exc:  # record the failure, then re-raise for the launcher
        status = f"failed: {exc!r}"
        raise
    finally:
        (log_dir / "run_done.json").write_text(json.dumps(
            {"status": status, "elapsed_seconds": round(time.time() - started, 1),
             "finished": time.strftime("%Y%m%d_%H%M%S")}, indent=1))


if __name__ == "__main__":
    main()
