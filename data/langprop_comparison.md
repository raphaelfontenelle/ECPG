# ECPG vs LangProp — Statistical Comparison

**Metric:** best_reward_ever (median of 21 deterministic evaluation episodes), identical protocol for all methods (same PolicyExecutor, same seeds).

**Compute budgets (declared):** LangProp = 10 initial policies + 200 sequential refinement steps = 210 LLM calls per run (single lineage, inherently sequential). ECPG = 30 generations x 21 population with up to MAX_ITERATIONS=3 refinements per individual. LangProp n=10 runs; ECPG and PPO n=30 runs (n declared per method).

**Statistics:** Mann-Whitney U (two-sided); Cohen's d with weighted pooled SD for unequal n: s_pooled = sqrt(((n1-1)s1^2 + (n2-1)s2^2)/(n1+n2-2)); CI95 via Student's t with df = n-1.

## Pendulum-v1

| Method | N | Mean | Std | CI95 | Min | Max |
|---|---|---|---|---|---|---|
| LangProp | 10 | -651.80 | 399.95 | ±286.09 | -969.28 | -127.98 |
| ECPG prop | 30 | -229.19 | 218.18 | ±81.46 | -801.67 | -122.64 |
| ECPG pod_rep | 30 | -166.99 | 110.14 | ±41.12 | -676.91 | -122.61 |
| PPO | 30 | -313.04 | 181.73 | ±67.85 | -631.54 | -124.63 |

| Comparison | Mann-Whitney U | p-value | Cohen's d | Effect |
|---|---|---|---|---|
| ECPG prop vs LangProp | 269.0 | 2.14e-04 | 1.551 | large |
| ECPG pod_rep vs LangProp | 278.0 | 6.82e-05 | 2.233 | large |

**Plateau (LangProp):** mean last improvement at step 99.4 of 208 total refinement steps.
Per run (last_improvement/total): 39/210, 194/203, 107/210, 192/202, 18/210, 81/210, 11/210, 198/210, 128/210, 26/210

## Swimmer-v5

| Method | N | Mean | Std | CI95 | Min | Max |
|---|---|---|---|---|---|---|
| LangProp | 10 | 35.96 | 33.32 | ±23.83 | 20.56 | 129.70 |
| ECPG prop | 30 | 231.02 | 97.42 | ±36.37 | 52.70 | 356.70 |
| ECPG pod_rep | 30 | 208.22 | 124.90 | ±46.63 | 9.47 | 356.06 |
| PPO | 30 | 131.57 | 2.19 | ±0.82 | 126.43 | 135.25 |

| Comparison | Mann-Whitney U | p-value | Cohen's d | Effect |
|---|---|---|---|---|
| ECPG prop vs LangProp | 293.0 | 8.55e-06 | 2.251 | large |
| ECPG pod_rep vs LangProp | 246.0 | 2.86e-03 | 1.562 | large |

**Plateau (LangProp):** mean last improvement at step 124.5 of 202 total refinement steps.
Per run (last_improvement/total): 74/208, 203/206, 199/205, 79/188, 61/205, 27/199, 195/208, 58/208, 188/206, 161/192

## HalfCheetah-v5

| Method | N | Mean | Std | CI95 | Min | Max |
|---|---|---|---|---|---|---|
| LangProp | 10 | 418.54 | 294.54 | ±210.69 | 63.70 | 1128.05 |
| ECPG prop | 30 | 1313.98 | 765.05 | ±285.64 | -577.46 | 2855.76 |
| ECPG pod_rep | 30 | 1004.27 | 571.59 | ±213.41 | -46.57 | 1893.10 |
| PPO | 30 | 5167.50 | 893.12 | ±333.46 | 2320.22 | 6267.66 |

| Comparison | Mann-Whitney U | p-value | Cohen's d | Effect |
|---|---|---|---|---|
| ECPG prop vs LangProp | 259.0 | 7.01e-04 | 1.310 | large |
| ECPG pod_rep vs LangProp | 240.0 | 5.18e-03 | 1.127 | large |

**Plateau (LangProp):** mean last improvement at step 85.5 of 206 total refinement steps.
Per run (last_improvement/total): 62/209, 25/209, 13/208, 8/208, 72/200, 127/205, 182/207, 156/202, 183/208, 27/203
