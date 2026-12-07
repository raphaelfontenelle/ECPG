"""Episode loops of the two evaluators of the comparison, LunarLander-v3, each with and without the no-op step.

mles_block   a copy of the episode loop of overlay/llm4ad/task/machine_learning/lunar_lander_ecpg/evaluation.py
             (the evaluator of the MLES runs): the program is a function choose_action(s, last_action, s_pre);
             numpy's and Python's generators are seeded with the episode seed; an invalid action fails the
             block; with the step, one action 0 is taken before the program acts and its reward is counted.
ecpg_block   a copy of run_block of overlay/example/mles_ecpg/ecpg_heldout_eval.py (the ECPG executor as the
             comparison re-ran it): the policy is a class, one instance serves the 21 episodes, the generators
             are seeded with 42 before the instance is built, an invalid action is clipped; there is no step.

Both return, per episode, the return and the reward of the no-op step (None when the step is not taken).
"""

import copy
import math
import platform
import random

import gymnasium as gym
import numpy as np

ENV_ID = "LunarLander-v3"
EPISODES = 21
MAX_STEPS = 1000
VALID_ACTIONS = (0, 1, 2, 3)
BLOCKS = {"evaluation": 42, "heldout": 100}   # first seed of each block; episode e uses first seed + e
MATH_NAMES = ("atan2", "atan", "asin", "acos", "sin", "cos", "tan", "sqrt", "exp", "log",
              "tanh", "pi", "fabs", "copysign", "floor", "ceil", "hypot", "degrees", "radians")

# How the MLES-side loop treats the first decision of the program.
WITH_STEP = "with_step"                    # the campaign: the step is taken, s_pre is the state before it
WITHOUT_STEP = "without_step"              # no step: the first call receives s_pre equal to s
STEP_REPEATED_STATE = "with_step_first_previous_state_repeated"   # the step is taken, the first s_pre equals s


def load_program(source: str):
    """exec an MLES program and give choose_action the fallback names the campaign evaluator gives."""
    space = {}
    exec(source, space)
    func = space["choose_action"]
    g = func.__globals__
    g.setdefault("math", math)
    g.setdefault("np", np)
    for name in MATH_NAMES:
        g.setdefault(name, getattr(math, name))
    g.setdefault("sign", np.sign)
    g.setdefault("clip", np.clip)
    return func


def mles_episode(policy, seed: int, mode: str) -> tuple:
    np_state, py_state = np.random.get_state(), random.getstate()
    np.random.seed(seed); random.seed(seed)
    env = gym.make(ENV_ID)
    try:
        observation, _ = env.reset(seed=seed)
        action = 0
        total = 0.0
        first = None
        pre_observation = copy.deepcopy(observation)
        if mode != WITHOUT_STEP:
            observation, reward, terminated, truncated, _ = env.step(action)
            first = float(reward)
            total += first
            if mode == STEP_REPEATED_STATE:
                pre_observation = copy.deepcopy(observation)
        for i in range(1, MAX_STEPS + 1):
            raw = policy(observation, action, pre_observation)
            action = int(raw)
            if action not in VALID_ACTIONS:
                raise ValueError(f"policy returned invalid action {raw!r}")
            pre_observation = copy.deepcopy(observation)
            observation, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            if terminated or truncated or i == MAX_STEPS:
                break
        return total, first
    finally:
        np.random.set_state(np_state); random.setstate(py_state)
        env.close()


def mles_block(source: str, block: str, mode: str) -> dict:
    """21 episodes of one program; the program is loaded once for the block, as in a campaign evaluation."""
    out = {"returns": [], "reward_of_step": [], "problem": None}
    try:
        policy = load_program(source)
        for episode in range(EPISODES):
            total, first = mles_episode(policy, BLOCKS[block] + episode, mode)
            out["returns"].append(total)
            out["reward_of_step"].append(first)
    except Exception as exc:
        out["problem"] = f"{type(exc).__name__}: {exc}"[:200]
    return out


def ecpg_block(code: str, block: str, noop: bool) -> dict:
    out = {"returns": [], "reward_of_step": [], "problem": None}
    env = gym.make(ENV_ID)
    try:
        namespace = {"__name__": "ecpg_policy"}
        exec(compile(code.strip(), "<ecpg policy>", "exec"), namespace)
        np.random.seed(42)
        random.seed(42)
        policy = namespace["Policy"](env.observation_space.shape[0], env.action_space.n)
        for episode in range(EPISODES):
            state, _ = env.reset(seed=BLOCKS[block] + episode)
            total, steps, done, first = 0, 0, False, None
            if noop:
                state, reward, terminated, truncated, _ = env.step(0)
                first = float(reward)
                total += reward
                done = terminated or truncated
            while not done and steps < MAX_STEPS:
                action = policy(state)
                action = int(action) if not isinstance(action, (int, np.integer)) else action
                action = max(0, min(action, env.action_space.n - 1))
                state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                total += reward
                steps += 1
            out["returns"].append(float(total))
            out["reward_of_step"].append(first)
    except Exception as exc:
        out["problem"] = f"{type(exc).__name__}: {exc}"[:200]
    finally:
        env.close()
    return out


def versions() -> dict:
    return {"python": platform.python_version(), "gymnasium": gym.__version__, "numpy": np.__version__,
            "Box2D": __import__("Box2D").__version__}
