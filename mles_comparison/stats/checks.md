# ECPG and MLES: checks made after the results pack

Built by `stats/build_checks.py` from the files under `checks/`. Do not edit by hand.

## 1. Answers whose `{thought}` spans several lines

Source: `checks/thought_rule_rates_20261206_125818.json` (written 2026-12-06 12:56:05), made by `overlay/example/mles_ecpg/thought_rule_rates.py` from the stored answers of the counted runs.

MLES as released keeps an answer only when it holds a function and a `{thought}` that opens and closes on one line; an answer without such a thought is dropped, code included. Every campaign run also accepted a thought that spans several lines. The table sorts every answer the runs received. "Accepted" is what the campaign rule kept and passed on for evaluation (one line or several lines).

| Group | Runs | Answers received | Accepted | Thought on one line | Thought over several lines (dropped by MLES as released) | No braces at all (dropped under both rules) | No function | No answer |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| A, LunarLander-v3 | 10 | 7,539 | 7,230 | 3,071 (42.5%) | 4,159 (57.5%) | 309 | 0 | 0 |
| A, Pendulum-v1 | 10 | 21,158 | 18,928 | 6,934 (36.6%) | 11,994 (63.4%) | 2,230 | 0 | 0 |
| B, LunarLander-v3 | 10 | 7,340 | 7,230 | 3,789 (52.4%) | 3,441 (47.6%) | 110 | 0 | 0 |
| B, Pendulum-v1 | 10 | 19,274 | 18,930 | 10,564 (55.8%) | 8,366 (44.2%) | 344 | 0 | 0 |
| All | 40 | 55,311 | 52,318 | 24,358 (46.6%) | 27,960 (53.4%) | 2,993 | 0 | 0 |

Percentages are shares of the accepted answers. Of all 55,311 answers received, 44.0% have a one-line thought and 94.6% were accepted by the campaign rule. Per run, the share of several-line answers among the accepted ones goes from 29.6% to 77.7% (40 runs).

### By operator: one line / several lines / no braces

| Operator | A, LunarLander-v3 | A, Pendulum-v1 | B, LunarLander-v3 | B, Pendulum-v1 |
|---|--:|--:|--:|--:|
| Initialization | 177 / 13 / 0 | 191 / 0 / 0 | 0 / 194 / 0 | 14 / 183 / 0 |
| e1 | 108 / 1,725 / 2 | 155 / 5,071 / 15 | 492 / 1,292 / 2 | 1,545 / 3,224 / 2 |
| e2 | 1,706 / 126 / 3 | 4,849 / 395 / 0 | 1,531 / 207 / 47 | 4,175 / 438 / 154 |
| m1 | 608 / 1,200 / 32 | 1,143 / 3,815 / 284 |  |  |
| m1_M |  |  | 769 / 961 / 57 | 2,315 / 2,280 / 174 |
| m2 | 472 / 1,095 / 272 | 596 / 2,713 / 1,931 |  |  |
| m2_M |  |  | 997 / 787 / 4 | 2,515 / 2,241 / 14 |

### Answers that held the best program of each run

The program of every accepted answer is matched to the evaluation records by its hash. A run counts under "several lines only" when every answer that held its best program had a several-line thought. The matched budget reads each run at its first 600 (LunarLander-v3) or 1,677 (Pendulum-v1) evaluation records.

| Group | Budget | Several lines only | One line only | Both kinds | Not found |
|---|---|--:|--:|--:|--:|
| A, LunarLander-v3 | full | 5 | 4 | 1 | 0 |
| A, LunarLander-v3 | matched | 5 | 4 | 1 | 0 |
| A, Pendulum-v1 | full | 6 | 4 | 0 | 0 |
| A, Pendulum-v1 | matched | 5 | 4 | 1 | 0 |
| B, LunarLander-v3 | full | 5 | 5 | 0 | 0 |
| B, LunarLander-v3 | matched | 5 | 5 | 0 | 0 |
| B, Pendulum-v1 | full | 6 | 4 | 0 | 0 |
| B, Pendulum-v1 | matched | 5 | 5 | 0 | 0 |
| All | full | 22 | 17 | 1 | 0 |
| All | matched | 20 | 18 | 2 | 0 |

### Consistency

- Runs made with the several-line rule: 40 of 40.
- Answers cut in the call log: 0.
- Evaluation records not explained by a stored answer: 0.
- Accepted answers without an evaluation record: 24, 32, 32, 32 per group (120 in all). In every run this number equals the accepted answers minus the evaluation records: yes; they are the answers received but not yet evaluated when the run reached its budget.
- Accepted answers whose program has a score: 23,475 with a one-line thought and 26,987 with a several-line thought (53.5% several lines).
- One-line answers whose first braces sit in the code and not in a thought, which the released rule keeps as they are: 146, 464, 80, 39 per group.

These are counts over the answers the runs received. They are not a replay of the search under the released rule, which would have gone on to ask for other answers.

## 2. Heuristic controller of the authors' template, with and without the no-op step

Source: `checks/heuristic_noop_check_20261206_145717.json`, made by `overlay/example/mles_ecpg/heuristic_noop_check.py` (python 3.11.16, gymnasium 1.3.0, numpy 1.26.4, Box2D 2.3.10).

The LunarLander-v3 template of the campaign leaves out the heuristic controller that the authors' template ships as its example body. The table scores that controller on the evaluation seeds (42 to 62). The campaign evaluator takes one no-op step before the policy acts, as the original MLES task does; the ECPG executor does not.

| | Median | Mean | Lowest | Highest | Episodes at 200 or more |
|---|--:|--:|--:|--:|--:|
| Campaign evaluator (has the no-op step) | 266.42 | 244.51 | -141.52 | 297.09 | 19 of 21 |
| Copy of its loop, with the no-op step | 266.42 | 244.51 | -141.52 | 297.09 | 19 of 21 |
| Copy of its loop, without the no-op step | 263.33 | 256.50 | 32.74 | 304.32 | 20 of 21 |

- The copy of the loop with the step gives exactly the returns of the campaign evaluator: yes.
- Median with the step minus median without it: +3.09.
- Episodes that change side of the 200 level: 3 of 21 (seeds 44, 46, 54).
- Largest change of one episode: 420.68 (seed 44); median absolute change: 9.65; episodes with the same return: 1.

| Seed | With the step | Without the step | Change |
|--:|--:|--:|--:|
| 42 | 270.35 | 255.99 | -14.36 |
| 43 | 276.09 | 274.77 | -1.32 |
| 44 | -141.52 | 279.17 | +420.68 |
| 45 | 254.50 | 254.57 | +0.07 |
| 46 | 197.01 | 263.33 | +66.32 |
| 47 | 262.75 | 261.69 | -1.06 |
| 48 | 241.87 | 241.87 | +0.00 |
| 49 | 259.57 | 259.66 | +0.09 |
| 50 | 280.70 | 285.19 | +4.49 |
| 51 | 287.59 | 273.87 | -13.72 |
| 52 | 293.46 | 303.85 | +10.39 |
| 53 | 246.79 | 253.90 | +7.11 |
| 54 | 297.09 | 32.74 | -264.35 |
| 55 | 211.95 | 304.32 | +92.37 |
| 56 | 279.42 | 291.97 | +12.55 |
| 57 | 246.65 | 233.23 | -13.42 |
| 58 | 295.63 | 255.49 | -40.14 |
| 59 | 288.60 | 278.94 | -9.65 |
| 60 | 266.42 | 266.02 | -0.40 |
| 61 | 251.96 | 248.73 | -3.23 |
| 62 | 267.81 | 267.26 | -0.56 |

This table is for this one controller. The step on the compared programs is in `stats/noop_step.md`.

## 3. ECPG runs: wall-clock time and LLM calls of the published runs

Source: `checks/ecpg_published_cost_20261206_161219.json`, made by `overlay/example/mles_ecpg/ecpg_published_cost.py` from the 780 run folders that `ecpg_selection_replay_20261204_193738.json` lists as published (26 configurations). The file `ecpg_published_cost_20261206_161219.out` is the printed output of the same job; it also holds the library versions of the environment of the ECPG campaigns.

Hours of a run: from the time stamp in its folder name to its newest file. A run resumed after an interruption counts the idle time, which is why medians are used.

| Configuration | Runs | Median hours per run | Median code-model calls | Median vision-model calls | Median of all LLM calls |
|---|--:|--:|--:|--:|--:|
| LunarLander-v3 BL | 30 | 0.44 | 360 | 0 | 360 |
| LunarLander-v3 BL2 | 30 | 1.07 | 720 | 0 | 720 |
| LunarLander-v3 prop | 30 | 3.65 | 689 | 287 | 976 |
| LunarLander-v3 ab1 | 30 | 4.81 | 764 | 325 | 1,090 |
| LunarLander-v3 ab2 | 30 | 2.62 | 644 | 322 | 966 |
| LunarLander-v3 ab3 | 30 | 2.78 | 686 | 0 | 686 |
| LunarLander-v3 ab4 | 30 | 1.37 | 422 | 0 | 422 |
| LunarLander-v3 pod_rep | 30 | 2.35 | 688 | 288 | 976 |
| LunarLander-v3 metrics | 30 | 4.18 | 682 | 288 | 970 |
| LunarLander-v3 full | 30 | 3.85 | 687 | 289 | 976 |
| Reacher-v5 BL | 30 | 0.34 | 360 | 0 | 360 |
| Reacher-v5 BL2 | 30 | 1.53 | 720 | 0 | 720 |
| Reacher-v5 prop | 30 | 2.62 | 642 | 306 | 947 |
| Reacher-v5 ab1 | 30 | 3.22 | 717 | 344 | 1,060 |
| Reacher-v5 ab2 | 30 | 2.27 | 644 | 322 | 965 |
| Reacher-v5 ab3 | 30 | 2.89 | 638 | 0 | 638 |
| Reacher-v5 ab4 | 30 | 0.79 | 338 | 0 | 338 |
| Reacher-v5 pod_rep | 30 | 2.67 | 640 | 306 | 950 |
| Reacher-v5 metrics | 30 | 2.77 | 642 | 309 | 952 |
| Reacher-v5 full | 30 | 2.54 | 643 | 310 | 953 |
| Swimmer-v5 prop | 30 | 24.86 | 1,696 | 1,106 | 2,802 |
| Swimmer-v5 pod_rep | 30 | 115.58 | 1,692 | 1,084 | 2,750 |
| Pendulum-v1 prop | 30 | 53.66 | 1,699 | 1,128 | 2,827 |
| Pendulum-v1 pod_rep | 30 | 19.90 | 1,708 | 1,124 | 2,832 |
| HalfCheetah-v5 prop | 30 | 25.08 | 1,654 | 1,087 | 2,747 |
| HalfCheetah-v5 pod_rep | 30 | 20.31 | 1,684 | 1,099 | 2,772 |

Totals, as the sum over configurations of the median hours per run times the number of runs:

- Ablation, 20 configurations: 1,463 hours; the medians go from 0.34 to 4.81 and their mean is 2.44 hours.
- Extended, 6 configurations: 7,782 hours as measured. The Swimmer-v5 pod_rep runs were interrupted and resumed (median 115.58 hours); with their time taken at the prop value the extended total is 5,060 hours.
- Ablation plus extended at the prop value: 6,523 hours.
- 33 of the 780 folders hold less than half of the median number of code versions of their configuration, or no initial prompt (a run resumed in a new folder), and 2 hold more than 1.25 times that median (repeated work). Without these folders the three totals are 1,459, 4,863 and 6,322 hours.

Refinement prompts (`improve_policy`) in the 30 published Pendulum-v1 pod_rep runs: 33,480.

Model files of the Ollama store, read from the manifest, the description and the parameter file of each tag:

| Tag | Family | Size | Quantization | Parameters shipped with the model |
|---|---|---|---|---|
| `qwen3-coder:30b` | qwen3moe | 30.5B | Q4_K_M | repeat_penalty 1.05, temperature 0.7, top_k 20, top_p 0.8 |
| `qwen3-vl:32b` | qwen3vl | 33.4B | Q4_K_M | temperature 1, top_k 20, top_p 0.95 |
| `qwen3-vl:32b-instruct` | qwen3vl | 33.4B | Q4_K_M | temperature 1, top_k 20, top_p 0.95 |
| `qwen3-vl:8b` | qwen3vl | 8.8B | Q4_K_M | temperature 1, top_k 20, top_p 0.95 |

## 4. Reacher-v5: draws of the random term of the best policy

Source: `checks/reacher_draws_20261206.json`, made by `ecpg_checks/reacher_draws.py` (python 3.13.18, gymnasium 1.0.0, numpy 2.4.4, mujoco 3.14.0, Box2D 2.3.10).

The policy draws an untrained projection in its constructor and blends it into the control signal with weight 0.7. Block medians on the evaluation seeds (42 to 62), ECPG executor:

- recorded score of the policy, from an unseeded draw: -5.43;
- NumPy seed 42 (Appendix B of the thesis): -6.18, and -6.59 on the held-out seeds;
- without the term (weights and bias zero): -5.51, and -5.81 on the held-out seeds;
- 200 draws (NumPy seeds 0 to 199): median of the block medians -5.72, mean -5.79, best -5.01, worst -7.14;
- draws at the recorded score or better: 48 of 200;
- draws better than the policy without the term: 61 of 200.

## 5. Pendulum-v1: the best policy against a dynamic-programming benchmark

Source: `checks/pendulum_benchmark_20261206.json`, made by `ecpg_checks/pendulum_benchmark.py` (python 3.13.18, gymnasium 1.0.0, numpy 2.4.4, mujoco 3.14.0, Box2D 2.3.10). The script is a second implementation, written from the description in the thesis; the published values (block median -121.52, mean over 1,050 episodes -138.72) come from the first one, which was not kept.

Policy, a new instance per episode. Evaluation seeds: median -122.60; 17 episodes from -124.86 to -115.57 and 4 expensive ones (below -200) from -236.39 to -351.11 (seeds 44, 46, 51, 53). Seeds 1000 to 2049: mean -157.19, median -122.88, 347 expensive of 1050 (33.0%); expensive in 346 of 351 episodes that start beyond 2.1 rad (98.6%) and in 1 of 699 others (0.1%).

| Grid | Actions (updates / rollout) | Block median | The expensive episodes | Policy minus benchmark on them | Mean over the 1,050 episodes | Expensive of 1,050 |
|---|---|--:|---|---|--:|--:|
| 181 x 141 | 17 / 41 | -121.50 | -216.9, -230.2, -234.9, -283.6 | -19.5, -41.9, -80.7, -67.5 | -138.70 | 320 (30.5%) |
| 361 x 281 | 33 / 81 | -121.49 | -216.3, -229.3, -232.9, -278.8 | -20.0, -42.8, -82.7, -72.3 | -137.90 | 320 (30.5%) |

## 6. The five best policies under two versions of the physics engine

Source: `checks/best_policies_mujoco_3.14.0_20261206.json` and `checks/best_policies_mujoco_3.3.7_20261206.json`, made by `ecpg_checks/best_policies.py` (ECPG executor, NumPy seeded with 42 before the policy is built). Median return on the evaluation seeds (42 to 62) / on the held-out seeds (100 to 120).

| Environment | gymnasium 1.0.0, mujoco 3.14.0, numpy 2.4.4 | gymnasium 1.2.2, mujoco 3.3.7, numpy 2.5.5 |
|---|--:|--:|
| LunarLander-v3 | 257.33 / 256.89 | 257.33 / 256.89 |
| Reacher-v5 | -6.18 / -6.59 | -6.18 / -6.59 |
| Swimmer-v5 | 356.70 / 355.35 | 356.70 / 355.35 |
| Pendulum-v1 | -122.61 / -240.18 | -122.61 / -240.18 |
| HalfCheetah-v5 | 2,762.08 / 2,811.47 | 2,855.76 / 2,798.28 |
