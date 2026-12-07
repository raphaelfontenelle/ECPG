"""Prompt template for Pendulum-v1 under the ECPG protocol.

Reuses the LLM4AD pendulum function and task description verbatim and only
adds the imports the generated code needs. The LLM4AD template imports no
``math``, and in the first smoke test 48 of 51 generated policies failed with
``NameError`` on ``atan2``/``math``; a second test failed on a bare ``sign``.
The LunarLander template avoids this class of error by importing numpy; this
one makes the provision explicit for both libraries.
"""

import re as _re

from llm4ad.task.machine_learning.pendulum.template import task_description  # noqa: F401
from llm4ad.task.machine_learning.pendulum.template import template_program as _base_program

PREFACE = (
    "import math\n"
    "from math import atan2, atan, asin, acos, sin, cos, tan, sqrt, exp, log, tanh, pi, fabs, copysign, "
    "floor, ceil, hypot, degrees, radians\n"
    "import numpy as np\n"
    "from numpy import sign, clip\n"
)

# Drop the base template's own numpy import (the preface already has it), keep everything else.
_body = _re.sub(r"^\s*import numpy as np\s*\n", "", _base_program.lstrip("\n"))
template_program = PREFACE + _body

__all__ = ["template_program", "task_description"]
