#!/usr/bin/env python3
"""Offline self-test of the ECPG-protocol evaluators. Run before every campaign.

    python3 example/mles_ecpg/selftest.py

Checks, without any LLM or GPU: both evaluators import, evaluate their own template
policy on the 21 thesis seeds, write the JSONL record, produce an evidence image,
rescue a policy that forgot to import math/numpy (the safety net), pass MLES the
templates checked here, and run a program built the MLES way with nothing rescued.
Exits non-zero on the first failure.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from llm4ad.task.machine_learning.lunar_lander_ecpg import LunarLanderECPGEvaluation  # noqa: E402
from llm4ad.task.machine_learning.lunar_lander_ecpg import evaluation as _ll_mod       # noqa: E402
from llm4ad.task.machine_learning.pendulum_ecpg import PendulumECPGEvaluation          # noqa: E402
from llm4ad.task.machine_learning.pendulum_ecpg.template import template_program as PEND_T  # noqa: E402
from llm4ad.task.machine_learning.moon_lander.template import template_program as LL_HEURISTIC  # noqa: E402
from llm4ad.task.machine_learning.lunar_lander_ecpg.template import template_program as LL_T   # noqa: E402

FORGETFUL_PENDULUM = """
def choose_action(x, y, av, last_action):
    theta = atan2(y, x)
    return float(clip(-2.0 * sign(theta) - 0.5 * av, -2, 2))
"""


def function_of(program: str):
    ns = {}
    exec(compile(program, "<selftest>", "exec"), ns)
    return [v for v in ns.values() if isinstance(v, types.FunctionType) and v.__code__.co_filename == "<selftest>"][-1]


def check(label: str, evaluator, program: str, expect_valid: bool = True) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ev = evaluator(whocall="mles", records_path=f"{tmp}/e.jsonl", programs_dir=f"{tmp}/p")
        t0 = time.time()
        out = ev.evaluate_program(program, function_of(program))
        dt = time.time() - t0
        rec = json.loads(Path(f"{tmp}/e.jsonl").read_text().splitlines()[-1])
    valid = out is not None and rec["returns"] is not None
    assert valid == expect_valid, f"{label}: expected valid={expect_valid}, got {valid}, failures={rec['failures'][:2]}"
    if valid:
        assert len(rec["returns"]) == 21 and abs(rec["median_return"] - out["score"]) < 1e-9, f"{label}: record/score mismatch"
        assert len(out["image"]) > 1000, f"{label}: evidence image missing"
    print(f"OK  {label:38s} score={None if out is None else round(out['score'], 1):>10}  "
          f"eval={dt:.2f}s  failures={len(rec['failures'])}")


def check_templates_in_use() -> None:
    """The evaluators must hand MLES the ECPG templates checked here, not the LLM4AD originals."""
    for name, evaluator, expected in (("LunarLander", LunarLanderECPGEvaluation, LL_T),
                                      ("Pendulum", PendulumECPGEvaluation, PEND_T)):
        used = evaluator(whocall="mles").template_program
        assert used == expected, f"{name}: the evaluator passes MLES a different template than the one checked here"
    imports = [l for l in PEND_T.splitlines() if l.startswith(("import ", "from "))]
    assert any(l.startswith("import math") for l in imports), "Pendulum template lost its import preface"
    print(f"OK  evaluators pass the ECPG templates to MLES (Pendulum preface: {len(imports)} import lines)")


def check_mles_built_program() -> None:
    """Build a Pendulum program exactly as MLES does (generated body grafted onto the evaluator's template,
    run through SecureEvaluator) and require that it executes with nothing rescued: the preface must cover it."""
    import ast
    from llm4ad.base import SampleTrimmer, SecureEvaluator, TextFunctionProgramConverter
    with tempfile.TemporaryDirectory() as tmp:
        ev = PendulumECPGEvaluation(whocall="mles", records_path=f"{tmp}/e.jsonl", programs_dir=f"{tmp}/p")
        a = [x.arg for n in ast.parse(ev.template_program).body if isinstance(n, ast.FunctionDef) for x in n.args.args]
        body = f"    theta = atan2({a[1]}, {a[0]})\n    return float(clip(-2.0 * sign(theta) - 0.5 * {a[2]}, -pi, pi))\n"
        function = SampleTrimmer.sample_to_function(body, ev.template_program)
        program = TextFunctionProgramConverter.function_to_program(function, ev.template_program)
        out = SecureEvaluator(ev).evaluate_program(program)
        rec = json.loads(Path(f"{tmp}/e.jsonl").read_text().splitlines()[-1])
        saved = Path(f"{tmp}/p/{rec['program_sha1']}.py").read_text()
    assert out is not None and rec["returns"] is not None, f"MLES-built program failed: {rec['failures'][:2]}"
    assert rec["rescued_names"] == [], f"preface does not cover {rec['rescued_names']}"
    assert saved.lstrip().startswith("import math"), "saved program does not start with the import preface"
    print(f"OK  Pendulum program built the MLES way         score={round(out['score'], 1):>10}  rescued=[]  (saved file is standalone)")


def _red_png_base64() -> str:
    import base64, io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(1, 1), dpi=64)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", facecolor="red")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def provider_checks(url: str, model: str, vision_model: str | None = None, vision_url: str | None = None,
                    think: bool | None = None) -> None:
    """Live checks: plain prompt, messages=, and whether an image is really SEEN (not just accepted)."""
    from llm4ad.tools.llm.ollama_chat import OllamaChatLLM
    llm = OllamaChatLLM(model, base_url=url, num_ctx=4096, think=think, vision_model=vision_model, vision_url=vision_url)
    print(f"--  capabilities {model}: {llm.capabilities}" + (f" | {vision_model}: {llm.vision_capabilities}" if vision_model else ""))
    t0 = time.time(); r = llm.draw_sample("Reply with the single word OK.")
    print(f"OK  provider plain prompt                      {time.time()-t0:5.1f}s  -> {r.strip()[:40]!r}")
    t0 = time.time(); r = llm.draw_sample("", messages=[{"role": "user", "content": [{"type": "text", "text": "Reply with the single word OK."}]}])
    print(f"OK  provider messages= (text parts)            {time.time()-t0:5.1f}s  -> {r.strip()[:40]!r}")
    try:
        t0 = time.time()
        r = llm.draw_sample("What is the dominant colour of this image? Answer with one word.", image64s=[_red_png_base64()])
        sees = "red" in r.lower()
        served = vision_model or model
        print(f"{'OK ' if sees else '!! '} image SEEN by {served:<26} {time.time()-t0:5.1f}s  -> {r.strip()[:40]!r}")
        assert sees, f"{served} received the image but did not name its colour: it did not see it"
        t0 = time.time()
        llm.draw_sample("A pendulum hangs straight down at rest. In two sentences, how would you swing it up with limited torque?")
        last = llm.last_call
        setting = {None: "default", True: "on", False: "off"}[think]
        print(f"--  reasoning check (think={setting}): {time.time()-t0:5.1f}s, {last.get('eval_tokens')} output tokens, "
              f"{last.get('thinking_chars')} characters of reasoning")
        if think is False:
            assert not last.get("thinking_chars"), "think=off was sent but the model still returned reasoning text"
    except RuntimeError as exc:
        assert "vision capability" in str(exc), exc
        print(f"OK  image REFUSED for text-only {model}: never dropped silently")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ollama-url", default=None, help="also run live provider checks against this Ollama")
    ap.add_argument("--model", default="qwen3-coder:30b")
    ap.add_argument("--think", choices=["default", "on", "off"], default="default")
    ap.add_argument("--vision-model", default=None)
    ap.add_argument("--vision-url", default=None)
    args = ap.parse_args()
    check("LunarLander neutral template (what MLES sees)", LunarLanderECPGEvaluation, LL_T)
    check("LunarLander Gymnasium heuristic (reference)", LunarLanderECPGEvaluation, LL_HEURISTIC)
    check("Pendulum template policy", PendulumECPGEvaluation, PEND_T)
    check("Pendulum policy without imports (safety net)", PendulumECPGEvaluation, FORGETFUL_PENDULUM)
    check_templates_in_use()
    check_mles_built_program()
    assert len(_ll_mod.EVALUATION_SEEDS) == 21 and _ll_mod.EVALUATION_SEEDS[0] == 42
    if args.ollama_url:
        provider_checks(args.ollama_url, args.model, args.vision_model, args.vision_url,
                        {"default": None, "on": True, "off": False}[args.think])
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
