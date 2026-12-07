"""Evaluate a published ECPG policy the way the ECPG executor does.

One policy instance serves a whole block of episodes, episode e is reset with seed first_seed + e,
and a continuous action is wrapped in an array and clipped to the action space. With rng_seed set,
NumPy's and Python's global generators are seeded before the policy is built, as in Appendix B of
the thesis; this matters only for a policy that draws numbers in its constructor (Reacher-v5).
"""

import glob
import os
import platform
import random
import types

import gymnasium as gym
import numpy as np

ENVIRONMENTS = ("LunarLander-v3", "Reacher-v5", "Swimmer-v5", "Pendulum-v1", "HalfCheetah-v5")


def policy_file(ecpg_repo: str, env_name: str) -> str:
    found = sorted(glob.glob(os.path.join(ecpg_repo, "policies", env_name, "*_policy.py")))
    if len(found) != 1:
        raise SystemExit(f"Expected one policy file under policies/{env_name} of {ecpg_repo}, found {len(found)}.")
    return found[0]


def load(source: str, name: str = "policy"):
    module = types.ModuleType(name)
    exec(compile(source, name, "exec"), module.__dict__)
    return module.Policy


def block(env_name: str, Policy, first_seed: int, episodes: int = 21, rng_seed=None, fresh: bool = False) -> list:
    """Returns of one block. fresh=True builds a new policy instance for every episode."""
    env = gym.make(env_name)
    discrete = hasattr(env.action_space, "n")
    dims = (env.observation_space.shape[0], env.action_space.n if discrete else env.action_space.shape[0])
    if rng_seed is not None:
        np.random.seed(rng_seed)
        random.seed(rng_seed)
    policy = Policy(*dims)
    returns = []
    for episode in range(episodes):
        if fresh and episode:
            policy = Policy(*dims)
        state, _ = env.reset(seed=first_seed + episode)
        total, done = 0.0, False
        while not done:
            action = policy(state)
            if discrete:
                action = max(0, min(int(action), env.action_space.n - 1))
            else:
                if np.isscalar(action):
                    action = np.array([action])
                action = np.clip(action, env.action_space.low, env.action_space.high)
            state, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            done = terminated or truncated
        returns.append(total)
    env.close()
    return returns


def versions() -> dict:
    out = {"python": platform.python_version(), "gymnasium": gym.__version__, "numpy": np.__version__}
    for name in ("mujoco", "Box2D"):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = "not installed"
    return out
