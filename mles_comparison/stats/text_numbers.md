# ECPG and MLES: numbers of the running text

Built by `stats/build_text_numbers.py` from `results/` (`heldout_cap_20261203_202444.json`, `heldout_20261203_181207.json`, `ecpg_heldout_20261203_200902.json`, `mles_runs.csv` and the evaluation records of each run), `checks/ecpg_published_cost_20261206_161219.json` and `checks/pendulum_starts_20261207.json`.

## 1. Candidate programs and LLM calls per run

ECPG prop, the 30 published runs of each environment (prompt files of each kind):

| Environment | Code versions: mean | lowest | highest | Code-model calls (versions and fixes) | Vision-model calls | All LLM calls |
|---|--:|--:|--:|--:|--:|--:|
| LunarLander-v3 | 599.7 | 546 | 614 | 689.2 | 287.7 | 976.9 |
| Pendulum-v1 | 1,677.3 | 1,585 | 1,720 | 1,692.2 | 1,122.1 | 2,814.3 |

MLES, the 10 counted runs of each condition (the record cutoff is the mean number of ECPG code versions):

| Condition | Environment | Sample budget | Evaluation records: mean | lowest | highest | With a score | Record cutoff | With a score within the cutoff | Runs whose best program within the cutoff is not the best of the whole run | LLM calls: mean |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| A | LunarLander-v3 | 720 | 720.6 | 720 | 722 | 699.8 | 600 | 583.2 | 4 of 10 | 753.9 |
| B | LunarLander-v3 | 720 | 719.8 | 719 | 720 | 686.3 | 600 | 572.2 | 6 of 10 | 734.0 |
| A and B | LunarLander-v3 | | 720.2 | 719 | 722 | 693.0 | | | | |
| A | Pendulum-v1 | 1,890 | 1,889.6 | 1,888 | 1,890 | 1,841.7 | 1,677 | 1,638.7 | 7 of 10 | 2,115.8 |
| B | Pendulum-v1 | 1,890 | 1,889.8 | 1,888 | 1,890 | 1,818.4 | 1,677 | 1,614.3 | 2 of 10 | 1,927.4 |
| A and B | Pendulum-v1 | | 1,889.7 | 1,888 | 1,890 | 1,830.0 | | | | |

- LunarLander-v3: 720.2 MLES evaluation records per run against 599.7 ECPG code versions, 20% more.
- Pendulum-v1: 1,889.7 MLES evaluation records per run against 1,677.3 ECPG code versions, 13% more.

## 2. Runs at the success level on Pendulum-v1 (matched budget, evaluation seeds)

Success level: above -150. ECPG prop: 23 of 30 runs.

| Group | Runs at the success level | Fisher exact p against ECPG prop |
|---|--:|--:|
| MLES A (text) | 10 of 10 | 0.1612 |
| MLES B (full) | 10 of 10 | 0.1612 |
| both conditions pooled (not planned) | 20 of 20 | 0.0328 |

What a group of 10 runs can show against 23 of 30: 10 of 10 gives p = 0.161; 4 of 10 gives p = 0.052; 3 of 10 gives p = 0.018.

## 3. Drop from the evaluation seeds to the held-out seeds at the matched budget

| Group | Environment | Mean on 42+e | Mean on 100+e | Mean drop | Wilcoxon signed-rank p | Runs at the success level on 42+e | Of these, also on 100+e |
|---|---|--:|--:|--:|--:|--:|--:|
| ECPG prop (rerun) | LunarLander-v3 | 52.50 | -5.13 | 57.63 | 6.3e-05 | 9 of 30 | 4 |
| MLES A (text) | LunarLander-v3 | 178.20 | 43.02 | 135.18 | 0.002 | 5 of 10 | 1 |
| MLES B (full) | LunarLander-v3 | 217.15 | 156.16 | 61.00 | 0.02 | 8 of 10 | 6 |
| ECPG prop (rerun) | Pendulum-v1 | -230.37 | -551.07 | 320.70 | 1.9e-09 | 23 of 30 | 4 |
| MLES A (text) | Pendulum-v1 | -124.79 | -502.19 | 377.40 | 0.002 | 10 of 10 | 1 |
| MLES B (full) | Pendulum-v1 | -125.05 | -498.89 | 373.84 | 0.002 | 10 of 10 | 0 |

For ECPG the 42+e column is the re-evaluation of the best policy of each run. The same table at the full budget is in `stats/tables.md`.

## 4. Pendulum-v1: stored episode returns by the initial angle of the episode

Starts with an initial angle above 2.1 rad: 4 of 21 on the evaluation seeds (seeds 44, 46, 51, 53) and 14 of 21 on the held-out seeds; the smallest of the latter is at 2.105 rad. Episodes with a return above -150, all runs of a group pooled:

| Group | Budget | Up to the threshold, 42+e | Up to the threshold, 100+e | Above it, 42+e | Above it, 100+e |
|---|---|--:|--:|--:|--:|
| ECPG prop | matched | 357/510 = 70.0% | 141/210 = 67.1% | 0/120 | 18/420 |
| MLES A | matched | 140/170 = 82.4% | 58/70 = 82.9% | 0/40 | 7/140 |
| MLES B | matched | 129/170 = 75.9% | 52/70 = 74.3% | 0/40 | 0/140 |
| ECPG prop | full | 357/510 = 70.0% | 141/210 = 67.1% | 0/120 | 18/420 |
| MLES A | full | 138/170 = 81.2% | 56/70 = 80.0% | 0/40 | 7/140 |
| MLES B | full | 126/170 = 74.1% | 53/70 = 75.7% | 0/40 | 0/140 |

Above the threshold, the three groups together at the matched budget: 0 of 200 episodes on the evaluation seeds and 25 of 700 on the held-out seeds. The ECPG policies are the same at both budgets. These shares are descriptive.

