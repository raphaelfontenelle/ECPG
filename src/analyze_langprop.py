#!/usr/bin/env python3
"""
ECPG vs LangProp - Statistical comparison for thesis (Ch 3.6 / Ch 5).
Reads:  langprop_outputs/*/checkpoints/experiment_state.json  (LangProp, n=10)
        results_30runs.json                                    (ECPG + PPO, n=30)
Writes: langprop_comparison.md  +  langprop_results.json

Statistics:
  - Mann-Whitney U (two-sided), suitable for unequal n (30 vs 10)
  - Cohen's d with WEIGHTED pooled SD for unequal n:
      s_pooled = sqrt(((n1-1)*s1^2 + (n2-1)*s2^2) / (n1+n2-2))
    (the equal-n simplification sqrt((s1^2+s2^2)/2) is NOT valid here)
  - CI95 via Student's t (df = n-1)
  - Plateau analysis: last refinement step with improvement, per run
Run:  python3 analyze_langprop.py
"""
import json, glob, os
from pathlib import Path
import numpy as np
from scipy import stats as st

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
LANGPROP_OUTPUTS = REPO_ROOT / "langprop_outputs"

ENVS = ["Pendulum-v1", "Swimmer-v5", "HalfCheetah-v5"]
T_CRIT = {10: 2.262, 30: 2.045}  # two-sided 95%, df = n-1


def sstats(values):
    v = np.array(values, dtype=float)
    n = len(v)
    t = T_CRIT.get(n, 1.96)
    return {
        "n": n,
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)),
        "ci95": float(t * v.std(ddof=1) / np.sqrt(n)),
        "min": float(v.min()),
        "max": float(v.max()),
        "values": [float(x) for x in v],
    }


def cohen_d_unequal(a, b):
    """Cohen's d with weighted pooled SD (valid for unequal n)."""
    a, b = np.array(a, float), np.array(b, float)
    n1, n2 = len(a), len(b)
    sp = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    return float((a.mean() - b.mean()) / sp)


def effect_label(d):
    d = abs(d)
    if d < 0.2: return "negligible"
    if d < 0.5: return "small"
    if d < 0.8: return "medium"
    return "large"


# ---------------- load LangProp ----------------
lp_vals = {e: [] for e in ENVS}
lp_plateau = {e: [] for e in ENVS}   # (last_improvement_step, total_steps)

for d in sorted(glob.glob(str(LANGPROP_OUTPUTS / "*"))):
    name = os.path.basename(d)
    if "_run99_" in name:            # exclude smoke test
        continue
    env = name.split("_langprop")[0]
    if env not in lp_vals:
        continue
    ck = json.load(open(os.path.join(d, "checkpoints", "experiment_state.json")))
    lp_vals[env].append(ck["best_reward_ever"])

    hist = []
    for g in ck.get("all_generations", []):
        if isinstance(g, list) and g and "reward" in g[0]:
            hist.append(g[0]["reward"])
    best, last_imp = -float("inf"), 0
    for i, r in enumerate(hist):
        if isinstance(r, (int, float)) and r > best:
            best, last_imp = r, i
    lp_plateau[env].append((last_imp, len(hist)))

# ---------------- load ECPG + PPO ----------------
R = json.load(open(DATA_DIR / "results_30runs.json"))

results = {}
md = []
md.append("# ECPG vs LangProp — Statistical Comparison")
md.append("")
md.append("**Metric:** best_reward_ever (median of 21 deterministic evaluation episodes), "
          "identical protocol for all methods (same PolicyExecutor, same seeds).")
md.append("")
md.append("**Compute budgets (declared):** LangProp = 10 initial policies + 200 sequential "
          "refinement steps = 210 LLM calls per run (single lineage, inherently sequential). "
          "ECPG = 30 generations x 21 population with up to MAX_ITERATIONS=3 refinements per "
          "individual. LangProp n=10 runs; ECPG and PPO n=30 runs (n declared per method).")
md.append("")
md.append("**Statistics:** Mann-Whitney U (two-sided); Cohen's d with weighted pooled SD "
          "for unequal n: s_pooled = sqrt(((n1-1)s1^2 + (n2-1)s2^2)/(n1+n2-2)); "
          "CI95 via Student's t with df = n-1.")
md.append("")

for env in ENVS:
    lpv = lp_vals[env]
    if not lpv:
        md.append(f"## {env}\n\n(no LangProp data found)\n")
        continue

    ec_prop = R["extended"][env]["prop"]["values"]
    ec_pod  = R["extended"][env]["pod_rep"]["values"]
    ppo     = R["ppo"][env]["values"]

    s_lp   = sstats(lpv)
    s_prop = sstats(ec_prop)
    s_pod  = sstats(ec_pod)
    s_ppo  = sstats(ppo)

    u_p, p_p = st.mannwhitneyu(ec_prop, lpv, alternative="two-sided")
    d_p      = cohen_d_unequal(ec_prop, lpv)
    u_d, p_d = st.mannwhitneyu(ec_pod, lpv, alternative="two-sided")
    d_d      = cohen_d_unequal(ec_pod, lpv)

    plat = lp_plateau[env]
    mean_last = np.mean([p[0] for p in plat]) if plat else float("nan")
    mean_tot  = np.mean([p[1] for p in plat]) if plat else float("nan")

    results[env] = {
        "langprop": s_lp,
        "ecpg_prop": {k: s_prop[k] for k in ("n", "mean", "std", "ci95", "min", "max")},
        "ecpg_pod_rep": {k: s_pod[k] for k in ("n", "mean", "std", "ci95", "min", "max")},
        "ppo": {k: s_ppo[k] for k in ("n", "mean", "std", "ci95", "min", "max")},
        "tests": {
            "prop_vs_langprop":    {"U": float(u_p), "p": float(p_p), "cohen_d": d_p,
                                    "effect": effect_label(d_p)},
            "pod_rep_vs_langprop": {"U": float(u_d), "p": float(p_d), "cohen_d": d_d,
                                    "effect": effect_label(d_d)},
        },
        "plateau": {"mean_last_improvement_step": float(mean_last),
                    "mean_total_steps": float(mean_tot),
                    "per_run": [{"last_improvement": a, "total": b} for a, b in plat]},
    }

    md.append(f"## {env}")
    md.append("")
    md.append("| Method | N | Mean | Std | CI95 | Min | Max |")
    md.append("|---|---|---|---|---|---|---|")
    for label, s in (("LangProp", s_lp), ("ECPG prop", s_prop),
                     ("ECPG pod_rep", s_pod), ("PPO", s_ppo)):
        md.append(f"| {label} | {s['n']} | {s['mean']:.2f} | {s['std']:.2f} | "
                  f"±{s['ci95']:.2f} | {s['min']:.2f} | {s['max']:.2f} |")
    md.append("")
    md.append("| Comparison | Mann-Whitney U | p-value | Cohen's d | Effect |")
    md.append("|---|---|---|---|---|")
    md.append(f"| ECPG prop vs LangProp | {u_p:.1f} | {p_p:.2e} | {d_p:.3f} | {effect_label(d_p)} |")
    md.append(f"| ECPG pod_rep vs LangProp | {u_d:.1f} | {p_d:.2e} | {d_d:.3f} | {effect_label(d_d)} |")
    md.append("")
    md.append(f"**Plateau (LangProp):** mean last improvement at step "
              f"{mean_last:.1f} of {mean_tot:.0f} total refinement steps.")
    per = ", ".join(f"{a}/{b}" for a, b in plat)
    md.append(f"Per run (last_improvement/total): {per}")
    md.append("")

with open(DATA_DIR / "langprop_comparison.md", "w") as f:
    f.write("\n".join(md))
with open(DATA_DIR / "langprop_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n".join(md))
print("\nSaved: langprop_comparison.md + langprop_results.json")
