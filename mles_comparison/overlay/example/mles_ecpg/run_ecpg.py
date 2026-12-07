#!/usr/bin/env python3
"""Launch one MLES run under the ECPG evaluation protocol, for any supported environment.

Every run writes, under its own log directory:
  run_meta.json      configuration and start time (written before the search starts)
  evaluations.jsonl  one line per evaluated program: 21 raw returns, median, seeds, time
  programs/          every distinct program evaluated, named by its SHA-1
  run_done.json      elapsed time and final status (written at the end)
plus the MLES profiler output.

Usage (from the MLES repository root, inside the llm4ad_mles environment):
  python3 example/mles_ecpg/run_ecpg.py --env Pendulum-v1 --run 1 --ollama-url http://localhost:11434
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from llm4ad.method.mles import MLES, MLESProfiler                                 # noqa: E402
from llm4ad.task.machine_learning.lunar_lander_ecpg import LunarLanderECPGEvaluation  # noqa: E402
from llm4ad.task.machine_learning.pendulum_ecpg import PendulumECPGEvaluation         # noqa: E402
from llm4ad.tools.llm.ollama_chat import OllamaChatLLM                            # noqa: E402
import operator_label                                                             # noqa: E402  (same directory)
import thought_rule                                                               # noqa: E402  (same directory)

BUNDLE = "v13"  # version of the mles_ecpg bundle that made the run, stored in run_meta.json

# ECPG call budgets per environment, matched to the regime in which the thesis ran it:
#   LunarLander-v3 (ablation): 20 generations x 18 individuals x up to 2 evaluated versions = 720
#   Pendulum-v1 (extended):    30 generations x 21 individuals x up to 3 evaluated versions = 1890
# Operators whose prompts carry images (MLES operator names, typos included).
DIRECT_IMAGE_OPS = {"m1_M", "m2_M", "e2_M", "m1_only_image", "m1_M_nothought", "m2_M_nothought"}
IMAGE_OPS = DIRECT_IMAGE_OPS | {"m1_only_imagedescribtion", "m2_only_imagedescribtion"}

ENVIRONMENTS = {
    "LunarLander-v3": {"evaluation": LunarLanderECPGEvaluation, "max_steps": 1000, "budget": 720},
    "Pendulum-v1":    {"evaluation": PendulumECPGEvaluation,    "max_steps": 200,  "budget": 1890},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--env", required=True, choices=sorted(ENVIRONMENTS))
    p.add_argument("--run", type=int, required=True, help="run index, 1..N")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    p.add_argument("--model", default="qwen3-coder:30b")
    p.add_argument("--num-ctx", type=int, default=16384)
    p.add_argument("--samples", type=int, default=None, help="max_sample_nums; default = ECPG budget of the env")
    p.add_argument("--pop-size", type=int, default=16)
    p.add_argument("--samplers", type=int, default=4)
    p.add_argument("--evaluators", type=int, default=4)
    p.add_argument("--operators", default="e1,e2,m1_M,m2_M",
                   help="MLES: e1,e2,m1_M,m2_M   EoH baseline: e1,e2,m1,m2")
    p.add_argument("--seed-path", default="", help="warm-start population JSON; empty = cold start")
    p.add_argument("--max-steps", type=int, default=None, help="episode length; default = env protocol")
    p.add_argument("--log-root", default="logs/mles_ecpg")
    p.add_argument("--tag", default="", help="free label stored in run_meta.json")
    p.add_argument("--debug", action="store_true", help="MLES debug mode: print prompts and tracebacks")
    p.add_argument("--think", choices=["default", "on", "off"], default="default",
                   help="reasoning of thinking-capable models: model default, forced on, or switched off")
    p.add_argument("--thought-multiline", action="store_true",
                   help="accept a {thought} that spans several lines; MLES as released requires it on one line")
    p.add_argument("--vision-model", default=None, help="route image-bearing calls to this model (condition B-prime)")
    p.add_argument("--vision-url", default=None, help="Ollama URL of the vision model; default = --ollama-url")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    spec = ENVIRONMENTS[args.env]
    samples = args.samples or spec["budget"]
    max_steps = args.max_steps or spec["max_steps"]

    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_dir = REPO_ROOT / args.log_root / args.env / f"run_{args.run:02d}_{stamp}"
    log_dir.mkdir(parents=True, exist_ok=False)

    task = spec["evaluation"](
        whocall="mles", run_mode="Training", max_steps=max_steps,
        records_path=str(log_dir / "evaluations.jsonl"),
        programs_dir=str(log_dir / "programs"),
    )
    meta = {
        "environment": args.env, "run": args.run, "started": stamp, "tag": args.tag, "bundle": BUNDLE,
        "llm": {"provider": "OllamaChatLLM (/api/chat, Modelfile sampling defaults)", "model": args.model,
                "base_url": args.ollama_url, "num_ctx": args.num_ctx},
        "search": {"max_sample_nums": samples, "pop_size": args.pop_size,
                   "num_samplers": args.samplers, "num_evaluators": args.evaluators,
                   "operators": args.operators.split(","),
                   "thought_multiline": args.thought_multiline,
                   "seed_path": args.seed_path or None, "warm_start": bool(args.seed_path)},
        "protocol": {"fitness": "median of 21 episode returns, raw Gymnasium reward",
                     "execution_preamble": [l for l in getattr(task, "template_program", "").splitlines()
                                           if l.startswith(("import ", "from "))],
                     "safety_net_names": list(__import__(spec["evaluation"].__module__, fromlist=["SAFETY_NET_NAMES"]).SAFETY_NET_NAMES),
                     "seeds": list(task.instance_set.values()),
                     "heldout_seeds": list(task.ins_to_be_solve_set.values()),
                     "max_steps": max_steps},
    }
    (log_dir / "run_meta.json").write_text(json.dumps(meta, indent=1))

    if args.thought_multiline:
        thought_rule.install()
    llm = OllamaChatLLM(args.model, base_url=args.ollama_url, num_ctx=args.num_ctx,
                        think={"default": None, "on": True, "off": False}[args.think],
                        vision_model=args.vision_model, vision_url=args.vision_url,
                        log_path=str(log_dir / "llm_calls.jsonl"),
                        labeler=(operator_label.make_labeler(args.operators.split(","))
                                 if operator_label.supported(args.operators.split(",")) else None))
    ops = set(args.operators.split(","))
    if args.vision_model and ops & DIRECT_IMAGE_OPS:
        sys.exit(f"With --vision-model (decoupled perception) use m1_only_imagedescribtion/m2_only_imagedescribtion; "
                 f"{sorted(ops & DIRECT_IMAGE_OPS)} would make the vision model write the code.")
    if ops & IMAGE_OPS and not args.vision_model and llm.capabilities is not None and "vision" not in llm.capabilities:
        sys.exit(f"{args.model} has no vision capability {llm.capabilities}; operators {sorted(ops & IMAGE_OPS)} "
                 f"need images. Use a vision model, or --vision-model with the description operators.")
    meta["llm"].update({"think": args.think, "vision_model": args.vision_model, "vision_url": args.vision_url or (args.ollama_url if args.vision_model else None),
                        "capabilities": llm.capabilities, "vision_capabilities": llm.vision_capabilities})
    (log_dir / "run_meta.json").write_text(json.dumps(meta, indent=1))
    method = MLES(
        llm=llm,
        profiler=MLESProfiler(log_dir=str(log_dir), log_style="complex", run_mode="Training",
                              using_algo_designed_path=""),
        evaluation=task,
        max_sample_nums=samples, max_generations=None, pop_size=args.pop_size,
        num_samplers=args.samplers, num_evaluators=args.evaluators, debug_mode=args.debug,
        operators=tuple(args.operators.split(",")),
        seed_path=args.seed_path,   # "" = no warm start (MLES rejects None)
    )

    started = time.time()
    status = "completed"
    try:
        print(f"[{args.env} run {args.run:02d}] budget {samples} samples, logs in {log_dir}", flush=True)
        print(f"[{args.env} run {args.run:02d}] thought rule: "
              + ("line breaks accepted (deviation from MLES as released)" if args.thought_multiline
                 else "one line only (MLES as released)"), flush=True)
        method.run()
    except BaseException as exc:  # Ctrl-c and scancel must not be recorded as a completed run
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else f"failed: {exc!r}"
        raise
    finally:
        registered = getattr(method, "_tot_sample_nums", None)
        if status == "completed" and registered is not None and registered < samples:
            status = f"incomplete: {registered} of {samples} samples"
        (log_dir / "run_done.json").write_text(json.dumps(
            {"status": status, "samples_registered": registered, "elapsed_seconds": round(time.time() - started, 1),
             "llm_calls": llm.calls, "llm_failures": llm.failures, "llm_refusals": llm.refusals,
             "finished": time.strftime("%Y%m%d_%H%M%S")}, indent=1))


if __name__ == "__main__":
    main()
