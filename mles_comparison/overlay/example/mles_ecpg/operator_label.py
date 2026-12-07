"""Name the MLES operator behind an LLM call from the instruction text of its prompt.

MLES logs the operator only for samples it registers. A call whose answer is discarded leaves no trace
of which operator made it, and with several samplers the order of calls no longer tells. The provider
therefore labels every call when it is made, using one sentence that MLES writes in that operator's
prompt and in no other prompt of the same run (prompt.py). The label goes to llm_calls.jsonl as
``operator`` and changes nothing in the request.

Only the operators of conditions A and B are covered. For any other operator set run_ecpg.py does not
install the labeler, and parse_doctor.py falls back to labels by position.
"""
from __future__ import annotations

INIT = "Initialization"
_DESCRIBE = "Please start by providing a detailed description and analysis of the execution result, enclosed within"
SIGNATURES = [  # checked in this order; every phrase must occur in the prompt text. Whole instruction
    # sentences are used, so that words in a parent's code or description cannot be taken for them.
    (INIT, ("You are assigned as an expert to solve the following task:",)),
    ("e2", ("Please help me create a new algorithm that has a totally different form from the given ones "
            "but can be motivated from them.",)),
    ("e1", ("Please help me create a new algorithm that has a totally different form from the given ones.",)),
    ("m1", ("Please assist in designing an improved version of the algorithm. Your task involves the following steps:",)),
    ("m2", ("Please help optimize the algorithm by modifying its parameter settings. Follow these steps:",)),
    ("m2_M", (_DESCRIBE, "2. Create a new algorithm that has a different parameter settings of the algorithm provided.")),
    ("m1_M", (_DESCRIBE, "2. Propose an enhanced algorithm. Use concise language to describe the core idea")),
]
COVERED = {name for name, _ in SIGNATURES}


def supported(operators) -> bool:
    return set(operators) <= COVERED


def make_labeler(operators):
    """Return text -> operator name, restricted to Initialization and the operators of this run."""
    allowed = set(operators) | {INIT}
    rules = [(name, phrases) for name, phrases in SIGNATURES if name in allowed]

    def label(text: str) -> str:
        for name, phrases in rules:
            if all(phrase in text for phrase in phrases):
                return name
        return "unknown"
    return label
