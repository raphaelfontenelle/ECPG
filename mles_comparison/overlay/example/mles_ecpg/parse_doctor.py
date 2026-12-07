#!/usr/bin/env python3
"""Follow every logged LLM call of an MLES run to its end and report, per operator, where samples are lost.

    python3 example/mles_ecpg/parse_doctor.py logs/mles_ecpg/Pendulum-v1/run_96_<stamp>

Needs a run made with the v8+ provider (responses stored in llm_calls.jsonl); v11+ stores them whole.

Each call is replayed through the real llm4ad chain, exactly as MLESSampler.get_thought_and_function
does (thought = first single-line {...}; code = everything after the first column-0 'def'; function =
that body grafted onto the task template). When MLES would have accepted the sample, the program it
would have built is hashed and looked up in evaluations.jsonl. Every call therefore ends in one place:

    LOST       the parser found no thought or no function; MLES discards such a response silently
    INVALID    the program was evaluated and failed (error type taken from the evaluation record)
    VALID      the program was evaluated and has a score
    NO RECORD  parsed, but no evaluation record carries its hash (evaluation timed out or was killed)
    LOG CUT    the log holds only the first part of the answer, so the call cannot be replayed

LOG CUT concerns the log, not the run: providers before v11 kept the first 6,000 characters of each
answer. A cut answer that would otherwise end in LOST or NO RECORD is reported as LOG CUT, because MLES
saw the whole answer and may have done something else with it. The last lines of the report count the
evaluation records that no logged answer accounts for; with a complete log that number is zero.

The thought rule is the one the run used: MLES as released requires the {thought} on one line; runs made
with --thought-multiline (search.thought_multiline in run_meta.json) accept line breaks inside the braces.
For as-released runs the report separates answers whose thought spans several lines from answers with no
braces at all, and counts how many more answers the multi-line rule would have sent to evaluation.

The last lines also count repeated scores. MLES treats a sample as a duplicate when its score equals one
already in the population (population.py, has_duplicate_function); under seeded evaluation two programs
with the same behavior have exactly the same score, so repeated scores bound the samples lost that way.

A second check explains many INVALID programs: MLES keeps only the body of the target function, so
helper functions, classes and module-level variables written around it are dropped. Calls whose answer
had such code are marked "[dropped: ...]". That mark comes from parsing the fenced code and is a
heuristic: it says the code was there, not that the program needed it.

Operators: runs made with the v13 provider carry the operator of every call in the log (named from the
prompt's own instruction text), which is exact for any number of samplers. Older logs are labeled by
position, exact only for single-sampler runs: initialization calls are recognized by their prompt and
evolution calls follow the operator cycle of run_meta.json in order.

Prints one block per operator and a funnel for the whole run, and writes one example response per
(operator, outcome) to parse_doctor_examples.txt in the run directory.
"""
from __future__ import annotations

import ast
import collections
import hashlib
import importlib
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from llm4ad.base import SampleTrimmer, TextFunctionProgramConverter  # noqa: E402
from llm4ad.method.mles.sampler import MLESSampler  # noqa: E402
import thought_rule  # noqa: E402  (same directory)

# The template is read from the evaluator module, so it is by construction the one the run used.
EVALUATORS = {
    "Pendulum-v1": "llm4ad.task.machine_learning.pendulum_ecpg.evaluation",
    "LunarLander-v3": "llm4ad.task.machine_learning.lunar_lander_ecpg.evaluation",
}
INIT_HEAD = "You are assigned as an expert to solve"
STAGES = ("VALID", "INVALID", "NO RECORD", "LOST", "LOG CUT")
MULTILINE_LOSS = "{thought} spans several lines (one line required)"
OLD_LOG_CAP = 6000  # providers before v11 stored at most this many characters of each response


def dropped_top_level(response: str, function_name: str) -> list:
    """Kinds of top-level code in the answer that MLES drops (it keeps only the target function's body)."""
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", response, re.S)
    try:
        tree = ast.parse("\n".join(blocks) if blocks else response)
    except SyntaxError:
        return []
    kinds = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name != function_name:
            kinds.add("helper function")
        elif isinstance(node, ast.ClassDef):
            kinds.add("class")
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            kinds.add("module-level variable")
    return sorted(kinds)


def cut_in_log(call: dict) -> bool:
    """True when the log holds less than the full response."""
    response = call.get("response")
    if response is None:
        return False
    if call.get("response_len") is not None:
        return call["response_len"] > len(response)
    return len(response) == OLD_LOG_CAP  # old log: no length field, the cap is the only trace


def follow(response, template: str, function_name: str, evaluations: dict) -> tuple:
    """Return (stage, outcome, hash of the matched evaluation record or None) for one logged response."""
    if response is None:
        return "LOST", "no response (the call failed)", None
    thought = MLESSampler.trim_thought_from_response(response)
    try:
        code = SampleTrimmer.trim_preface_of_function(response)
        function = SampleTrimmer.sample_to_function(code, template)
    except Exception as exc:  # propagates out of the MLES loop, which drops the sample
        return "LOST", f"parser raised {type(exc).__name__}", None

    col0_defs = re.findall(r"^def\s+(\w+)", response, re.M)
    if function is None:
        if not col0_defs and re.search(r"^class\s+\w+", response, re.M):
            why = "no function: class-based answer, no column-0 def"
        elif not col0_defs and re.search(r"^[ \t]+def\s+\w+", response, re.M):
            why = "no function: only indented defs"
        elif not col0_defs:
            why = "no function: no def at all"
        else:
            why = "no function: body did not parse"
        return "LOST", why + ("" if thought else "; no {thought} either"), None
    if thought is None:
        if thought_rule.thought_multiline(response) is not None:
            return "LOST", MULTILINE_LOSS, None
        return "LOST", "no {thought}: no braces in the answer", None

    program = TextFunctionProgramConverter.function_to_program(function, template)
    if program is None:
        return "LOST", "program could not be rebuilt from the function", None
    digest = hashlib.sha1(str(program).encode("utf-8")).hexdigest()
    record = evaluations.get(digest)
    if record is not None and record.get("median_return") is not None:
        return "VALID", "evaluated with a score", digest

    notes = []
    if col0_defs and col0_defs[0] != function_name:
        notes.append("body taken from a helper def, not the target")
    dropped = dropped_top_level(response, function_name)
    if dropped:
        notes.append("dropped: " + ", ".join(dropped))
    suffix = f" [{'; '.join(notes)}]" if notes else ""
    if record is None:
        return "NO RECORD", "parsed, no evaluation record" + suffix, None
    error = (record.get("failures") or [{}])[0].get("error", "unknown")
    kind = re.match(r"\s*([A-Za-z_]\w*)", error)
    return "INVALID", f"not executable ({kind.group(1) if kind else 'unknown'})" + suffix, digest


def load_evaluations(run_dir: Path) -> dict:
    path = run_dir / "evaluations.jsonl"
    if not path.exists():
        print("NOTE: no evaluations.jsonl in this run; parsed samples will show as NO RECORD.\n")
        load_evaluations.scores = []
        return {}
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    records = [r for r in records if r.get("mode", "training") == "training"]
    load_evaluations.scores = [r["median_return"] for r in records if r.get("median_return") is not None]
    return {r["program_sha1"]: r for r in records}


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__.split("\n\n")[1])
    run_dir = Path(sys.argv[1])
    meta = json.loads((run_dir / "run_meta.json").read_text())
    calls = [json.loads(line) for line in (run_dir / "llm_calls.jsonl").read_text().splitlines() if line.strip()]
    if not calls:
        sys.exit("llm_calls.jsonl is empty: the run made no LLM call.")
    if "response" not in calls[0]:
        sys.exit("This run predates response logging (needs the v8 provider).")
    template = importlib.import_module(EVALUATORS[meta["environment"]]).template_program
    function_name = re.search(r"^def\s+(\w+)", template, re.M).group(1)
    operators = meta["search"]["operators"]
    multiline = bool(meta["search"].get("thought_multiline", False))
    if multiline:
        thought_rule.install()
    print("Thought rule of this run: " + ("line breaks accepted (--thought-multiline)" if multiline
                                           else "one line only (MLES as released)"))
    evaluations = load_evaluations(run_dir)
    logged = all(call.get("operator") for call in calls)
    print("Operator labels: " + ("logged with each call (exact)" if logged else "by position"))
    if not logged and meta["search"]["num_samplers"] != 1:
        print("WARNING: more than one sampler and no logged labels; the operator labels below are unreliable "
              "(the whole-run funnel is still exact).\n")

    table = collections.defaultdict(collections.Counter)
    examples = {}
    matched = set()
    k = 0
    for call in calls:
        if logged:
            label = call["operator"]
        elif (call.get("prompt_head") or "").startswith(INIT_HEAD):
            label = "Initialization"
        else:
            label = operators[k % len(operators)]
            k += 1
        stage, outcome, digest = follow(call.get("response"), template, function_name, evaluations)
        if digest:
            matched.add(digest)
        if stage in ("LOST", "NO RECORD") and cut_in_log(call):
            kept = len(call["response"])
            stage, outcome = "LOG CUT", f"only the first {kept} characters of the answer are in the log"
        table[label][(stage, outcome)] += 1
        examples.setdefault((label, stage, outcome), call.get("response") or call.get("error") or "")

    totals = collections.Counter()
    for label in ["Initialization"] + list(operators) + ["unknown"]:
        if label not in table:
            continue
        by_stage = collections.Counter()
        for (stage, _), n in table[label].items():
            by_stage[stage] += n
        totals.update(by_stage)
        n_calls = sum(by_stage.values())
        unknown = f" ({by_stage['LOG CUT']} unknown)" if by_stage["LOG CUT"] else ""
        print(f"\n{label}: {n_calls} calls -> {n_calls - by_stage['LOST'] - by_stage['LOG CUT']} parsed -> "
              f"{by_stage['VALID']} valid{unknown}")
        for (stage, outcome), n in sorted(table[label].items(), key=lambda kv: (STAGES.index(kv[0][0]), -kv[1])):
            print(f"   {n:4d}  {stage:<9}  {outcome}")

    n_calls = sum(totals.values())
    parsed = n_calls - totals["LOST"] - totals["LOG CUT"]
    print(f"\nWhole run: {n_calls} calls -> {parsed} parsed ({100 * parsed / n_calls:.0f}%) -> "
          f"{totals['VALID']} valid ({100 * totals['VALID'] / n_calls:.0f}%)")
    if totals["VALID"]:
        print(f"           {n_calls / totals['VALID']:.1f} LLM calls per valid sample")

    recoverable = sum(n for counter in table.values() for (stage, outcome), n in counter.items()
                      if outcome == MULTILINE_LOSS)
    if not multiline:
        registered = n_calls - totals["LOST"] - totals["LOG CUT"]
        print(f"\nThought rule: answers lost only because the {{thought}} spans several lines: {recoverable}. "
              f"With line breaks accepted,\n              {registered + recoverable} answers would have reached "
              f"evaluation instead of {registered}.")
    scores = load_evaluations.scores
    repeats = len(scores) - len({round(v, 9) for v in scores})
    print(f"\nScores: {len(scores)} evaluations with a score, {len(scores) - repeats} distinct values; "
          f"{repeats} repeat an earlier score (MLES scores a duplicate as -inf).")
    scored = sum(1 for r in evaluations.values() if r.get("median_return") is not None)
    orphans = [d for d in evaluations if d not in matched]
    print(f"\nEvaluation records: {len(evaluations)} distinct programs ({scored} with a score); "
          f"{len(orphans)} accounted for by no logged answer.")
    if totals["LOG CUT"]:
        print(f"NOTE: {totals['LOG CUT']} answers are cut in the log (LOG CUT). Their fate is unknown here; the counts "
              f"above are a lower bound.\n      Logs written by the v11 provider keep whole answers.")
    elif orphans:
        print("NOTE: with a complete log this number should be zero; send these hashes for inspection: "
              + ", ".join(d[:10] for d in orphans[:5]))

    out = run_dir / "parse_doctor_examples.txt"
    with out.open("w") as handle:
        for (label, stage, outcome), text in sorted(examples.items()):
            handle.write(f"{'=' * 100}\n[{label}] {stage}: {outcome}\n{'-' * 100}\n{text}\n\n")
    print(f"\nOne example per (operator, outcome) written to {out}")


if __name__ == "__main__":
    main()
