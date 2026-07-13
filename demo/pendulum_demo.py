"""
Interpretability worked example -- Pendulum-v1 (ECPG best-median policy)
Reproduces: (1) baseline, (2) diagnosis of the hard seeds,
            (3) single-line edits, each one testing a hypothesis drawn from reading the code.

Usage:  pip install gymnasium
        python demo/pendulum_demo.py
        (POLICY_FILE points at the thesis best-median policy under policies/)
"""
import numpy as np, gymnasium as gym, statistics, types
from pathlib import Path

POLICY_FILE = Path(__file__).resolve().parent.parent / "policies" / "Pendulum-v1" / "gen29_pop19_iter2_policy.py"
SEEDS = [42 + i for i in range(21)]          # same protocol as the thesis: 21 deterministic seeds
SRC = open(POLICY_FILE).read()

def load(src, name):                          # compile a (possibly edited) version of the code
    m = types.ModuleType(name); exec(compile(src, name, "exec"), m.__dict__); return m

def evaluate(PolicyClass):                    # run 21 episodes, return {seed: return}
    out = {}
    for s in SEEDS:
        env = gym.make("Pendulum-v1"); obs, _ = env.reset(seed=int(s))
        pol = PolicyClass(3, 1)               # fresh policy per episode (resets internal state)
        total = 0.0; done = trunc = False
        while not (done or trunc):
            a = np.array(pol(obs), dtype=np.float32).reshape(env.action_space.shape)
            obs, r, done, trunc, _ = env.step(a); total += float(r)
        env.close(); out[s] = total
    return out

def report(tag, res):
    v = list(res.values()); fails = [s for s in SEEDS if res[s] < -200]
    print(f"{tag:<26} median {statistics.median(v):>8.2f} | mean {statistics.mean(v):>8.2f} "
          f"| worst {min(v):>8.1f} | fails {len(fails)} {fails}")
    return res

def time_to_upright(PolicyClass, seed):       # how many steps until the pole reaches the top
    env = gym.make("Pendulum-v1"); obs, _ = env.reset(seed=int(seed)); pol = PolicyClass(3, 1)
    th0 = float(np.arctan2(obs[1], obs[0])); step = 0; t_up = None; done = trunc = False
    while not (done or trunc):
        th = float(np.arctan2(obs[1], obs[0]))
        if abs(th) < 0.25 and t_up is None: t_up = step
        a = np.array(pol(obs), dtype=np.float32).reshape(env.action_space.shape)
        obs, r, done, trunc, _ = env.step(a); step += 1
    env.close(); return th0, t_up

def edited(replacements):                     # apply single-line edits, assert each anchor is unique
    s = SRC
    for old, new in replacements:
        assert s.count(old) == 1, f"anchor not unique: {old!r}"
        s = s.replace(old, new)
    return load(s, "edit").Policy

print("== 1. BASELINE (best-median) ==")
base = report("base", evaluate(load(SRC, "base").Policy))

print("\n== 2. DIAGNOSIS: why do 4 seeds cost more? ==")
P = load(SRC, "diag").Policy
for s in SEEDS:
    if base[s] < -200:
        th0, tup = time_to_upright(P, s)
        print(f"  seed {s}: initial theta {th0:+.2f} rad (near the bottom, +-pi), "
              f"reaches upright in {tup} steps -> return {base[s]:.0f}")
th0, tup = time_to_upright(P, 50)
print(f"  (good case) seed 50: initial theta {th0:+.2f} rad, "
      f"reaches upright in {tup} steps -> return {base[50]:.0f}")

print("\n== 3. SINGLE-LINE EDITS (each one tests a hypothesis from reading the code) ==")
report("E1 remove position term", evaluate(edited([
    ("action += 1.5 * np.sign(theta)", "action += 0.0 * np.sign(theta)")])))
report("E2 energy 2.0 -> 4.0", evaluate(edited([
    ("                action += 2.0", "                action += 4.0"),
    ("                action -= 2.0", "                action -= 4.0")])))
report("E3 swing threshold 0.25->0.40", evaluate(edited([
    ("self.swingup_threshold = 0.25", "self.swingup_threshold = 0.40")])))
report("E4 kick threshold 0.13 -> 0.6", evaluate(edited([
    ("if abs(theta) > 0.93 and abs(theta_dot) < 0.13:",
     "if abs(theta) > 0.93 and abs(theta_dot) < 0.6:")])))

print("\n== CONCLUSION ==")
print("No single-line edit yields a robust improvement. The policy sits at a well-tuned")
print("local optimum; the residual cost of the 4 seeds comes from the hardest initial")
print("condition (swinging up from rest, hanging downward), not from a fixable defect.")
