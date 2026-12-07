r"""Optional rule for the {thought} of an MLES answer: accept line breaks inside the braces.

MLES as released takes the thought with re.findall(r'\{.*?\}', response)[0]: the first pair of braces
that opens and closes on ONE line. An answer whose description is written as

    {
    My algorithm ...
    }

has no such pair, so MLES discards the whole answer, code included. The MLES sampler already reads its
other field, the image description, with re.DOTALL. This module applies the same flag to the thought and
changes nothing else. It is off unless run_ecpg.py is given --thought-multiline, and the choice is stored
in run_meta.json (search.thought_multiline) so that parse_doctor.py replays a run with the rule it used.
"""
from __future__ import annotations

import re

PATTERN = r'\{.*?\}'  # MLES's own pattern, unchanged


def thought_multiline(response) -> str | None:
    """First non-greedy {...} of the response, line breaks allowed inside the braces."""
    try:
        return re.findall(PATTERN, response, re.DOTALL)[0]
    except Exception:
        return None


def install() -> None:
    """Make every MLESSampler use the multi-line rule (process-wide)."""
    from llm4ad.method.mles.sampler import MLESSampler
    MLESSampler.trim_thought_from_response = classmethod(lambda cls, response: thought_multiline(response))
