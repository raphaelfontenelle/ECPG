# Data

Numerical records behind the results reported in the thesis. Every file is raw
enough that the published statistics can be recomputed from it.

## `langprop_results.json`

LangProp baseline, 30 runs per environment on Pendulum-v1, Swimmer-v5, and
HalfCheetah-v5, that is, the 90 runs reported in the thesis. Each environment
holds the LangProp results alongside the ECPG and PPO series used in the
comparison, the statistical tests, and the plateau analysis of the refinement
budget. This file supersedes an earlier version with 10 runs per environment.

## `integral_term_ablation.json`

Paired ablation of the integral action of the discovered Pendulum-v1 policy
(Section 5.8.1): 1,050 episodes on seeds 1000 to 2049, each run twice from the
same initial condition, once with the policy unchanged and once with the
integral gain set to zero. Produced by `analysis/integral_term_ablation.py`,
which regenerates this file from scratch.

Summary: setting the integral gain to zero reduces the mean residual angle over
the final five seconds from 0.0235 to 0.0140 degrees, a reduction of 40.7%,
with a smaller residual angle in 974 of the 1,050 episodes, while returns are
unchanged for practical purposes (largest per-episode change 0.003; 703
episodes above the fast swing-up threshold in both arms).

## `ppo_rlzoo/`

Per-run records of the tuned-PPO campaign on Swimmer-v5. See the README in that
directory.
