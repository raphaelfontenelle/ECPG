#!/usr/bin/env python3
"""Pendulum-v1: the best ECPG policy against a dynamic-programming benchmark, and the 1,050-episode check.

Written on 6 December 2026 from the description in the thesis (Section 5.7.4), independently of the
script that produced the published numbers, which was not kept. It is therefore a second
implementation, and its results differ from the published ones in the second decimal
(block median -121.50 here, -121.52 published; mean over 1,050 episodes -138.70 here, -138.72 published).

Benchmark: finite-horizon value iteration (200 steps) for the exact Pendulum-v1 dynamics on a grid in
(theta, theta_dot), bilinear interpolation, theta periodic; the greedy controller is then simulated on
the real environment, so its returns are attainable. Grids: 181 x 141 with 17 actions in the updates
and 41 in the rollout; with --fine also 361 x 281 with 33 and 81 actions.

Policy: a new instance per episode, as in demo/pendulum_demo.py of the ECPG repository.
Episodes: the evaluation seeds 42 to 62, and seeds 1000 to 2049 (the 1,050-episode check).
An episode counts as expensive when its return is below -200.

  python ecpg_checks/pendulum_benchmark.py --out checks/pendulum_benchmark_<date>.json --fine
"""

import argparse
import json
import statistics
from pathlib import Path

import gymnasium as gym
import numpy as np

import executor_protocol as ep

G, M, L, DT, MAX_SPEED, MAX_TORQUE, HORIZON = 10.0, 1.0, 1.0, 0.05, 8.0, 2.0, 200
EXPENSIVE = -200.0


def wrap(theta):
    return ((theta + np.pi) % (2 * np.pi)) - np.pi


def step(theta, speed, torque):
    """The step of gymnasium's Pendulum-v1: reward, then semi-implicit Euler."""
    reward = -(wrap(theta) ** 2 + 0.1 * speed ** 2 + 0.001 * torque ** 2)
    speed = np.clip(speed + (3 * G / (2 * L) * np.sin(theta) + 3.0 / (M * L ** 2) * torque) * DT, -MAX_SPEED, MAX_SPEED)
    return theta + speed * DT, speed, reward


class Benchmark:
    def __init__(self, n_theta: int, n_speed: int, n_update: int, n_rollout: int):
        self.n_theta, self.n_speed = n_theta, n_speed
        self.d_theta, self.d_speed = 2 * np.pi / (n_theta - 1), 2 * MAX_SPEED / (n_speed - 1)
        self.rollout_actions = np.linspace(-MAX_TORQUE, MAX_TORQUE, n_rollout)
        theta, speed = np.meshgrid(np.linspace(-np.pi, np.pi, n_theta), np.linspace(-MAX_SPEED, MAX_SPEED, n_speed), indexing="ij")
        moves = [step(theta, speed, u) for u in np.linspace(-MAX_TORQUE, MAX_TORQUE, n_update)]
        self.value = np.zeros((HORIZON + 1, n_theta, n_speed))
        for t in range(HORIZON - 1, -1, -1):
            best = np.full(theta.shape, -np.inf)
            for theta2, speed2, reward in moves:
                best = np.maximum(best, reward + self.interpolate(self.value[t + 1], theta2, speed2))
            self.value[t] = best

    def interpolate(self, value, theta, speed):
        x = (wrap(theta) + np.pi) / self.d_theta
        y = (np.clip(speed, -MAX_SPEED, MAX_SPEED) + MAX_SPEED) / self.d_speed
        i = np.clip(np.floor(x).astype(int), 0, self.n_theta - 2)
        j = np.clip(np.floor(y).astype(int), 0, self.n_speed - 2)
        a, b = x - i, y - j
        return (1 - a) * (1 - b) * value[i, j] + a * (1 - b) * value[i + 1, j] + (1 - a) * b * value[i, j + 1] + a * b * value[i + 1, j + 1]

    def episode(self, seed: int) -> float:
        env = gym.make("Pendulum-v1")
        env.reset(seed=int(seed))
        total = 0.0
        for t in range(HORIZON):
            theta, speed = (float(v) for v in env.unwrapped.state)
            theta2, speed2, reward = step(theta, speed, self.rollout_actions)
            torque = self.rollout_actions[int(np.argmax(reward + self.interpolate(self.value[t + 1], theta2, speed2)))]
            total += float(env.step(np.array([torque], dtype=np.float32))[1])
        env.close()
        return total


def policy_episode(Policy, seed: int) -> tuple:
    env = gym.make("Pendulum-v1")
    observation, _ = env.reset(seed=int(seed))
    start = float(env.unwrapped.state[0])
    policy, total, done = Policy(3, 1), 0.0, False
    while not done:
        action = np.array(policy(observation), dtype=np.float32).reshape(env.action_space.shape)
        observation, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        done = terminated or truncated
    env.close()
    return total, start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ecpg", default=str(Path(__file__).resolve().parents[2]),
                        help="the ECPG repository (default: the one that holds this folder)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--fine", action="store_true", help="also run the 361 x 281 grid")
    args = parser.parse_args()
    Policy = ep.load(Path(ep.policy_file(args.ecpg, "Pendulum-v1")).read_text())
    seeds = {"evaluation": list(range(42, 63)), "check_1050": list(range(1000, 2050))}
    policy = {name: [policy_episode(Policy, s) for s in block] for name, block in seeds.items()}
    out = {"versions": ep.versions(), "expensive_below": EXPENSIVE, "seeds": {k: [v[0], v[-1]] for k, v in seeds.items()},
           "policy": {name: {"returns": [r for r, _ in rows], "initial_angle": [a for _, a in rows]} for name, rows in policy.items()},
           "benchmark": {}}
    big = policy["check_1050"]
    far = [r < EXPENSIVE for r, a in big if abs(a) > 2.1]
    near = [r < EXPENSIVE for r, a in big if abs(a) <= 2.1]
    out["policy"]["check_1050"].update(mean=statistics.mean(r for r, _ in big), median=statistics.median(r for r, _ in big),
                                       expensive=sum(r < EXPENSIVE for r, _ in big),
                                       expensive_with_initial_angle_above_2_1=[sum(far), len(far)],
                                       expensive_with_initial_angle_up_to_2_1=[sum(near), len(near)])
    block = [r for r, _ in policy["evaluation"]]
    hard = [i for i, r in enumerate(block) if r < EXPENSIVE]
    out["policy"]["evaluation"].update(median=statistics.median(block), expensive_seeds=[seeds["evaluation"][i] for i in hard])
    print(f"policy: block median {statistics.median(block):.2f}; 1,050 episodes: mean {out['policy']['check_1050']['mean']:.2f}, "
          f"expensive {out['policy']['check_1050']['expensive']} ({sum(far)} of {len(far)} with |theta0| > 2.1, {sum(near)} of {len(near)} others)")
    for grid in [(181, 141, 17, 41)] + ([(361, 281, 33, 81)] if args.fine else []):
        bench = Benchmark(*grid)
        returns = {name: [bench.episode(s) for s in block_seeds] for name, block_seeds in seeds.items()}
        ev, bg = returns["evaluation"], returns["check_1050"]
        out["benchmark"]["x".join(str(g) for g in grid)] = {
            "grid": list(grid[:2]), "update_actions": grid[2], "rollout_actions": grid[3], "returns": returns,
            "block_median": statistics.median(ev), "expensive_block_returns": [ev[i] for i in hard],
            "policy_minus_benchmark_on_expensive": [block[i] - ev[i] for i in hard],
            "mean_1050": statistics.mean(bg), "expensive_1050": sum(r < EXPENSIVE for r in bg)}
        print(f"benchmark {grid[0]} x {grid[1]}: block median {statistics.median(ev):.2f}; the expensive episodes "
              f"{[round(ev[i], 1) for i in hard]}; 1,050 episodes: mean {statistics.mean(bg):.2f}, expensive {sum(r < EXPENSIVE for r in bg)}")
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
