# ECPG against the LangProp-like baseline

Built by `src/analyze_langprop.py` from `data/langprop_runs/` (the state file of each of the 90 baseline runs), `data/langprop_job_logs.csv` and `data/results_30runs.json`. Do not edit by hand.

**Score of a run:** the best median return of 21 seeded episodes that the run reached (`best_reward_ever`), with the same executor and the same seeds for every method.

**Budget of the baseline:** 10 initial policies and 200 sequential refinement steps, 210 LLM calls per run, a bank of 10 policies, no video and no vision model. ECPG: 30 generations, population 21, up to 3 versions per individual. 30 runs per method and environment.

**Statistics:** Mann-Whitney U, two-sided; Cohen's d with the pooled standard deviation (positive: ECPG higher); 95% interval of a mean with Student's t.

## Pendulum-v1

| Method | Runs | Mean | Standard deviation | 95% interval | Lowest | Highest |
|---|--:|--:|--:|--:|--:|--:|
| LangProp-like baseline | 30 | -707.06 | 363.24 | ±135.64 | -969.28 | -123.98 |
| ECPG prop | 30 | -229.19 | 218.18 | ±81.47 | -801.67 | -122.64 |
| ECPG pod_rep | 30 | -166.99 | 110.14 | ±41.13 | -676.91 | -122.61 |
| PPO | 30 | -313.04 | 181.73 | ±67.86 | -631.54 | -124.63 |

| Comparison | Mann-Whitney U | p | Cohen's d | Effect |
|---|--:|--:|--:|---|
| ECPG prop against the baseline | 810.0 | 1.04e-07 | 1.595 | large |
| ECPG pod_rep against the baseline | 822.0 | 3.87e-08 | 2.012 | large |

Runs with a score above -150: baseline 7 of 30, ECPG prop 23 of 30, ECPG pod_rep 24 of 30.

Most frequent score of the baseline: -953.79, in 8 runs (runs 1, 7, 15, 17, 18, 19, 20, 23). Run 7 reached it at entry 12 of its history (refinement step 2) and none of its remaining 198 entries is higher.

**Plateau.** Position of the last improvement in the history of a run, counted from 0: mean 99.6; mean length of the history 209.5 entries (from 202 to 210).

Per run, last improvement / entries: 39/210, 194/203, 107/210, 192/202, 18/210, 81/210, 11/210, 198/210, 128/210, 26/210, 122/210, 193/210, 198/210, 142/210, 63/210, 60/210, 96/210, 26/210, 22/210, 57/210, 86/210, 190/210, 86/210, 179/210, 22/210, 49/210, 205/210, 48/210, 54/210, 96/209

**Calls.** Of the 300 initial policies, 0 could not be scored. Of the 6,000 refinement steps, 5,941 returned a policy that was scored, 43 a rewrite that was not valid, and in 16 the LLM call failed (3 runs have at least one such step).

**Hours per run** (one GPU per run): median 0.20, from 0.14 to 9.36, sum of the 30 runs 22.8.

## Swimmer-v5

| Method | Runs | Mean | Standard deviation | 95% interval | Lowest | Highest |
|---|--:|--:|--:|--:|--:|--:|
| LangProp-like baseline | 30 | 52.99 | 65.41 | ±24.42 | 10.02 | 318.63 |
| ECPG prop | 30 | 231.02 | 97.42 | ±36.38 | 52.70 | 356.70 |
| ECPG pod_rep | 30 | 208.22 | 124.90 | ±46.64 | 9.47 | 356.06 |
| PPO | 30 | 131.57 | 2.19 | ±0.82 | 126.43 | 135.25 |

| Comparison | Mann-Whitney U | p | Cohen's d | Effect |
|---|--:|--:|--:|---|
| ECPG prop against the baseline | 846.0 | 5.00e-09 | 2.146 | large |
| ECPG pod_rep against the baseline | 718.0 | 7.66e-05 | 1.557 | large |

Runs with a score above 150: baseline 2 of 30, ECPG prop 21 of 30, ECPG pod_rep 21 of 30.

**Plateau.** Position of the last improvement in the history of a run, counted from 0: mean 105.5; mean length of the history 201.7 entries (from 139 to 209).

Per run, last improvement / entries: 74/208, 203/206, 199/205, 79/188, 61/205, 27/199, 195/208, 58/208, 188/206, 161/192, 94/206, 44/206, 107/205, 60/201, 47/208, 10/209, 174/206, 33/206, 165/208, 64/207, 63/209, 152/202, 105/139, 59/209, 191/193, 25/207, 137/184, 50/209, 149/206, 190/207

**Calls.** Of the 300 initial policies, 78 could not be scored. Of the 6,000 refinement steps, 5,746 returned a policy that was scored, 84 a rewrite that was not valid, and in 170 the LLM call failed (15 runs have at least one such step).

**Hours per run** (one GPU per run): median 0.87, from 0.35 to 12.32, sum of the 30 runs 50.7.

## HalfCheetah-v5

| Method | Runs | Mean | Standard deviation | 95% interval | Lowest | Highest |
|---|--:|--:|--:|--:|--:|--:|
| LangProp-like baseline | 30 | 298.87 | 295.23 | ±110.24 | -0.78 | 1128.05 |
| ECPG prop | 30 | 1313.98 | 765.05 | ±285.67 | -577.46 | 2855.76 |
| ECPG pod_rep | 30 | 1004.27 | 571.59 | ±213.44 | -46.57 | 1893.10 |
| PPO | 30 | 5167.50 | 893.12 | ±333.50 | 2320.22 | 6267.66 |

| Comparison | Mann-Whitney U | p | Cohen's d | Effect |
|---|--:|--:|--:|---|
| ECPG prop against the baseline | 786.0 | 7.04e-07 | 1.751 | large |
| ECPG pod_rep against the baseline | 752.0 | 8.29e-06 | 1.551 | large |

**Plateau.** Position of the last improvement in the history of a run, counted from 0: mean 106.6; mean length of the history 204.8 entries (from 187 to 209).

Per run, last improvement / entries: 62/209, 25/209, 13/208, 8/208, 72/200, 127/205, 182/207, 156/202, 183/208, 27/203, 142/209, 87/208, 103/202, 151/206, 193/206, 178/194, 159/209, 66/209, 7/207, 116/200, 111/208, 14/209, 123/206, 19/209, 161/197, 134/201, 152/205, 82/207, 142/187, 204/205

**Calls.** Of the 300 initial policies, 75 could not be scored. Of the 6,000 refinement steps, 5,814 returned a policy that was scored, 104 a rewrite that was not valid, and in 82 the LLM call failed (12 runs have at least one such step).

**Hours per run** (one GPU per run): median 0.70, from 0.30 to 4.29, sum of the 30 runs 34.4.

## All three environments

Hours of the 90 runs: 107.9 in sum, from 0.14 to 12.32 per run. Medians per environment: 0.20, 0.87, 0.70; 30 runs at the median of each environment: 53.2 hours.

Calls: 268 refinement steps with a failed LLM call, 231 rewrites that were not valid, 153 initial policies that could not be scored; 30 of the 90 runs have at least one failed call.
