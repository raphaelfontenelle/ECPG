"""Prompt template for LunarLander-v3 under the ECPG protocol.

The LLM4AD moon_lander template ships the classic Gymnasium heuristic
controller as the body of the example function. Evaluated under the thesis
protocol it scores a median of 266.4, above the best ECPG policy, so a search
that sees it in the prompt starts from a near solution. To compare search
methods rather than prompts, this template keeps the authors' signature,
docstring and task description unchanged and replaces the body with the
placeholder they left commented in their own template file (a random action),
the same convention the LLM4AD pendulum template follows.
"""

from llm4ad.task.machine_learning.moon_lander.template import (  # noqa: F401
    non_image_representation_explanation,
    task_description,
)

template_program = '''
import numpy as np

def choose_action(s: list, last_action: int, s_pre: list) -> int:
    """
    Selects an action for the Lunar Lander to achieve a safe landing at the target location (0, 0).

    Args:
        s (list or np.ndarray): The current state of the lander. Elements:
            s[0] - horizontal position (x)
            s[1] - vertical position (y)
            s[2] - horizontal velocity (v_x)
            s[3] - vertical velocity (v_y)
            s[4] - angle (radians)
            s[5] - angular velocity
            s[6] - 1 if the first leg is in contact with the ground, else 0
            s[7] - 1 if the second leg is in contact with the ground, else 0

        last_action (int): The action taken in the previous step. One of:
            0 - do nothing
            1 - fire left orientation engine
            2 - fire main (upward) engine
            3 - fire right orientation engine

        s_pre (list or np.ndarray): The state of the lander *before* the last action was executed. Elements:
            s_pre[0] - horizontal position (x) before the last action
            s_pre[1] - vertical position (y) before the last action
            s_pre[2] - horizontal velocity (v_x) before the last action
            s_pre[3] - vertical velocity (v_y) before the last action
            s_pre[4] - angle (radians) before the last action
            s_pre[5] - angular velocity before the last action
            s_pre[6] - 1 if the first leg was in contact with the ground before the last action, else 0
            s_pre[7] - 1 if the second leg was in contact with the ground before the last action, else 0

    Returns:
        int: The chosen action for the next step. One of:
            0 - do nothing
            1 - fire left orientation engine
            2 - fire main (upward) engine
            3 - fire right orientation engine
    """
    action = np.random.randint(4)  # Replace with actual policy logic
    return action
'''

__all__ = ["template_program", "task_description", "non_image_representation_explanation"]
