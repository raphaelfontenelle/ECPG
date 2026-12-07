# ECPG and MLES: numbers of the running text

Built by `stats/build_text_numbers.py` from `results/` (`heldout_cap_20261203_202444.json`, `heldout_20261203_181207.json`, `ecpg_heldout_20261203_200902.json`, `mles_runs.csv` and the evaluation records of each run), `checks/ecpg_published_cost_20261206_161219.json`, `checks/pendulum_starts_20261207.json` and `checks/seeding_check_20261207.json`.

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

## 5. The ECPG policies under the seeding rule and the action rule of the MLES-side evaluators

Source: `checks/seeding_check_20261207.json`, made by `evaluator_checks/seeding_check.py` (python 3.11.18, gymnasium 1.3.0, numpy 1.26.4, Box2D 2.3.10).

Besides the no-op step, the evaluators of the two sides differ in two rules. The MLES-side evaluators seed numpy's and Python's generators with the episode seed before every episode; the ECPG executor seeds nothing during a block (the comparison seeded the generators with 42 once, before the policy was built). The MLES-side LunarLander-v3 evaluator fails a program that returns an action outside 0 to 3, and the Pendulum-v1 one fails on a torque that is not finite; the ECPG executor clips the action (a torque beyond -2 to 2 is clipped on both sides). None of the best MLES programs draws random numbers or returned an invalid action (`stats/noop_step.md`), so the two rules cannot change an MLES score. Below, the best policy of each of the 30 published ECPG prop runs per environment, on both seed blocks: "as compared" is the loop of the comparison, "seeded before every episode" the same loop with the MLES-side seeding.

| Environment | Policies | Mention `random` | A return changes with the seeding | Returned an action that fails on the MLES side | Returned a torque beyond -2 to 2 (clipped on both sides) |
|---|--:|--:|--:|--:|--:|
| LunarLander-v3 | 30 | 6 | 4 | 0 | not applicable |
| Pendulum-v1 | 30 | 7 | 4 | 0 | 10 |

The policies whose returns change with the seeding are the same ones whose returns change when the generators are seeded once with 0 to 9 in place of 42. In the other policies that mention `random`, the 21 returns of both blocks are the same under every seeding tried: no draw reaches the action in these episodes.

Scores of the ECPG group and tests against MLES at the matched budget (Mann-Whitney, two-sided; Holm over the four planned tests, on the evaluation seeds):

| Environment | Seeds | Seeding of the ECPG policies | ECPG mean | ECPG runs at the success level | A: p (Holm) | B: p (Holm) |
|---|---|---|--:|--:|--:|--:|
| LunarLander-v3 | evaluation (42 to 62) | as compared | 52.50 | 9 of 30 | 0.0184 (0.0551) | 0.0014 (0.0055) |
| LunarLander-v3 | evaluation (42 to 62) | before every episode | 52.18 | 9 of 30 | 0.0184 (0.0551) | 0.0014 (0.0055) |
| LunarLander-v3 | held-out (100 to 120) | as compared | -5.13 | 4 of 30 | 0.0547 | 0.0023 |
| LunarLander-v3 | held-out (100 to 120) | before every episode | -4.56 | 4 of 30 | 0.0588 | 0.0026 |
| Pendulum-v1 | evaluation (42 to 62) | as compared | -230.48 | 23 of 30 | 0.2812 (0.5624) | 0.4822 (0.5624) |
| Pendulum-v1 | evaluation (42 to 62) | before every episode | -230.48 | 23 of 30 | 0.2812 (0.5624) | 0.4822 (0.5624) |
| Pendulum-v1 | held-out (100 to 120) | as compared | -551.07 | 4 of 30 | 0.6733 | 0.5019 |
| Pendulum-v1 | held-out (100 to 120) | before every episode | -551.53 | 4 of 30 | 0.6733 | 0.5019 |

The policies whose returns change with the seeding, by score (median of the 21 returns; the last column is the range of the score over the ten other seeds):

| Environment | Run | Seeds | As compared | Seeded before every episode | Generators seeded once with 0 to 9 |
|---|--:|---|--:|--:|--:|
| LunarLander-v3 | 2 | evaluation (42 to 62) | -43.54 | -43.54 | -43.54 to -43.54 |
| LunarLander-v3 | 2 | held-out (100 to 120) | -80.94 | -80.94 | -82.00 to -80.94 |
| LunarLander-v3 | 5 | evaluation (42 to 62) | -12.01 | -25.32 | -52.21 to -19.32 |
| LunarLander-v3 | 5 | held-out (100 to 120) | -62.17 | -45.12 | -69.84 to -27.09 |
| LunarLander-v3 | 16 | evaluation (42 to 62) | -111.22 | -112.40 | -116.01 to -109.36 |
| LunarLander-v3 | 16 | held-out (100 to 120) | -114.93 | -117.18 | -117.97 to -111.61 |
| LunarLander-v3 | 19 | evaluation (42 to 62) | 225.70 | 230.60 | 206.46 to 238.74 |
| LunarLander-v3 | 19 | held-out (100 to 120) | 241.41 | 243.52 | 186.29 to 249.60 |
| Pendulum-v1 | 17 | evaluation (42 to 62) | -125.15 | -125.15 | -125.15 to -125.15 |
| Pendulum-v1 | 17 | held-out (100 to 120) | -450.25 | -450.24 | -450.25 to -450.24 |
| Pendulum-v1 | 24 | evaluation (42 to 62) | -132.00 | -131.93 | -132.02 to -131.87 |
| Pendulum-v1 | 24 | held-out (100 to 120) | -674.70 | -687.58 | -689.28 to -674.67 |
| Pendulum-v1 | 27 | evaluation (42 to 62) | -127.13 | -127.13 | -127.14 to -127.11 |
| Pendulum-v1 | 27 | held-out (100 to 120) | -240.83 | -241.59 | -241.63 to -241.58 |
| Pendulum-v1 | 28 | evaluation (42 to 62) | -126.07 | -126.07 | -126.07 to -126.07 |
| Pendulum-v1 | 28 | held-out (100 to 120) | -128.88 | -128.88 | -128.88 to -128.88 |

Check against the returns stored by the cluster. LunarLander-v3: the returns as compared are equal to the stored ones (largest difference 0). Pendulum-v1: the machine of this check, with the same library versions, reproduces the stored returns only approximately, in the last digits for most policies and by more for the policies that never settle (the cause was not investigated):

| Seeds | Policies whose 21 returns are within 0.00001 of the stored ones | Policies whose score is within 0.00001 | Largest difference of a score | Group mean, stored | Group mean, as compared here |
|---|--:|--:|--:|--:|--:|
| evaluation (42 to 62) | 19 of 30 | 23 of 30 | 1.86 | -230.37 | -230.48 |
| held-out (100 to 120) | 20 of 30 | 25 of 30 | 0.02 | -551.07 | -551.07 |

The two seeding rules are compared on returns computed in the same run of the script. What is not measured: what a search would find under the rules of the other side; the numbers above are for the policies the runs produced.

