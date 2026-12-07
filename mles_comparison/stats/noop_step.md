# The no-op step of the MLES-side LunarLander-v3 evaluator, measured on the compared programs

Built by `stats/build_noop_step.py` from `checks/noop_step_best_20261206.json`, `checks/noop_step_sample_20261206.json` and `results/`. Do not edit by hand.

The evaluator of the MLES runs takes one no-op step (action 0) before the program acts and counts the reward of that step. The authors' moon-lander task takes the same step and leaves its reward out of the sum. The ECPG executor has no such step. Below, "with the step" is the evaluator of the MLES runs and "without the step" is the same loop without it, which is how the ECPG executor starts an episode.

Score of a program on a seed block: the median of its 21 returns. Success level: 200 or more. Matched budget: the best program among the first 600 evaluation records of each MLES run.

## 1. Checks

- Library versions of the runs: gymnasium 1.3.0, numpy 1.26.4, Box2D 2.3.10, Python 3.11.18 (the first three are those of the comparison).
- MLES: 40 program files, 30 distinct programs. Largest difference between the returns with the step and the returns stored in `results/analysis/`: 0.
- ECPG: 30 policies. Largest difference between the returns without the step and the stored returns: 0.
- Blocks that failed, with or without the step: 0. An invalid action fails a block in the MLES-side loop, so no best program returned one.
- Of the 30 distinct best MLES programs, 0 mention `random` and 0 keep state between calls (a `global` statement or an attribute set on the function).
- Reward of the no-op step in the 1,680 MLES episodes with the step: -2.13 to 1.72, median -0.84.

## 2. What the step is worth for a program

"Own" is the evaluator the program was evolved in (MLES: with the step; ECPG: without it), "other" the other one. Mean and median are taken over the runs of the group.

| Programs | Seeds | Mean score, own | Mean score, other | Mean change | Median change | Runs lower / higher / same | Wilcoxon p |
|---|---|--:|--:|--:|--:|--:|--:|
| MLES A, matched budget (10 runs) | evaluation (42 to 62) | 178.20 | 106.09 | -72.11 | -18.36 | 9 / 1 / 0 | 0.004 |
| MLES A, matched budget (10 runs) | held-out (100 to 120) | 43.02 | 76.94 | +33.92 | +3.64 | 3 / 5 / 2 | 0.312 |
| MLES B, matched budget (10 runs) | evaluation (42 to 62) | 217.15 | 189.64 | -27.52 | -3.45 | 6 / 3 / 1 | 0.129 |
| MLES B, matched budget (10 runs) | held-out (100 to 120) | 156.16 | 135.32 | -20.84 | +2.78 | 3 / 6 / 1 | 1.000 |
| MLES A, full budget (10 runs) | evaluation (42 to 62) | 181.71 | 130.72 | -50.99 | -9.87 | 8 / 2 / 0 | 0.010 |
| MLES A, full budget (10 runs) | held-out (100 to 120) | 75.67 | 77.87 | +2.19 | +0.00 | 4 / 4 / 2 | 0.742 |
| MLES B, full budget (10 runs) | evaluation (42 to 62) | 222.34 | 197.91 | -24.43 | -7.02 | 7 / 1 / 2 | 0.016 |
| MLES B, full budget (10 runs) | held-out (100 to 120) | 192.00 | 193.34 | +1.34 | +0.64 | 4 / 5 / 1 | 1.000 |
| ECPG prop (30 runs) | evaluation (42 to 62) | 52.50 | 44.74 | -7.77 | +0.00 | 10 / 3 / 17 | 0.075 |
| ECPG prop (30 runs) | held-out (100 to 120) | -5.13 | -3.52 | +1.61 | +0.00 | 11 / 5 / 14 | 0.134 |

The step changes two things for an MLES program: the episode starts one frame later, and the first call receives a true previous state (without the step the first call receives the same state twice). With the step kept and the first previous state repeated:

| Programs | Seeds | Mean score, with the step | Mean score, step kept and first previous state repeated | Runs with the same 21 returns |
|---|---|--:|--:|--:|
| MLES A, matched budget | evaluation (42 to 62) | 178.20 | 177.20 | 8 of 10 |
| MLES A, matched budget | held-out (100 to 120) | 43.02 | 44.15 | 7 of 10 |
| MLES B, matched budget | evaluation (42 to 62) | 217.15 | 217.15 | 10 of 10 |
| MLES B, matched budget | held-out (100 to 120) | 156.16 | 156.16 | 10 of 10 |
| MLES A, full budget | evaluation (42 to 62) | 181.71 | 179.57 | 8 of 10 |
| MLES A, full budget | held-out (100 to 120) | 75.67 | 78.52 | 7 of 10 |
| MLES B, full budget | evaluation (42 to 62) | 222.34 | 222.34 | 10 of 10 |
| MLES B, full budget | held-out (100 to 120) | 192.00 | 192.00 | 10 of 10 |

## 3. MLES against ECPG under one evaluator

Each line gives mean / median / runs at the success level of a group, and for each MLES condition against ECPG: Mann-Whitney p, Cohen's d, Fisher p. Holm is over the four planned tests (evaluation seeds); the two Pendulum-v1 tests are those of the comparison and are the two largest p in every line. The ECPG scores are the re-evaluated ones, the only ones that exist with the step.

| Budget | Seeds | Evaluator | ECPG | MLES A | A against ECPG | MLES B | B against ECPG | Holm A | Holm B |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|
| matched | evaluation (42 to 62) | as run (MLES with the step, ECPG without) | 52.50 / 2.39 / 9 of 30 | 178.20 / 215.30 / 5 of 10 | 0.0184, +0.96, 0.2779 | 217.15 / 236.64 / 8 of 10 | 0.0014, +1.27, 0.0093 | 0.0551 | 0.0055 |
| matched | evaluation (42 to 62) | both with the step | 44.74 / -11.05 / 8 of 30 | 178.20 / 215.30 / 5 of 10 | 0.0130, +1.04, 0.2464 | 217.15 / 236.64 / 8 of 10 | 0.0010, +1.36, 0.0068 | 0.0391 | 0.0039 |
| matched | evaluation (42 to 62) | both without the step | 52.50 / 2.39 / 9 of 30 | 106.09 / 89.98 / 3 of 10 | 0.1742, +0.41, 1.0000 | 189.64 / 228.97 / 7 of 10 | 0.0076, +1.03, 0.0588 | 0.5227 | 0.0303 |
| matched | held-out (100 to 120) | as run (MLES with the step, ECPG without) | -5.13 / -35.56 / 4 of 30 | 43.02 / -1.30 / 1 of 10 | 0.0547, +0.42, 1.0000 | 156.16 / 224.54 / 6 of 10 | 0.0023, +1.29, 0.0074 |  | |
| matched | held-out (100 to 120) | both with the step | -3.52 / -38.82 / 4 of 30 | 43.02 / -1.30 / 1 of 10 | 0.0350, +0.39, 1.0000 | 156.16 / 224.54 / 6 of 10 | 0.0035, +1.25, 0.0074 |  | |
| matched | held-out (100 to 120) | both without the step | -5.13 / -35.56 / 4 of 30 | 76.94 / 15.02 / 4 of 10 | 0.0350, +0.67, 0.0894 | 135.32 / 206.26 / 5 of 10 | 0.0057, +1.10, 0.0286 |  | |
| full | evaluation (42 to 62) | as run (MLES with the step, ECPG without) | 52.50 / 2.39 / 9 of 30 | 181.71 / 215.30 / 5 of 10 | 0.0155, +0.99, 0.2779 | 222.34 / 243.25 / 8 of 10 | 0.0006, +1.31, 0.0093 | 0.0465 | 0.0022 |
| full | evaluation (42 to 62) | both with the step | 44.74 / -11.05 / 8 of 30 | 181.71 / 215.30 / 5 of 10 | 0.0109, +1.07, 0.2464 | 222.34 / 243.25 / 8 of 10 | 0.0004, +1.40, 0.0068 | 0.0327 | 0.0018 |
| full | evaluation (42 to 62) | both without the step | 52.50 / 2.39 / 9 of 30 | 130.72 / 152.81 / 4 of 10 | 0.0776, +0.59, 0.7004 | 197.91 / 231.47 / 7 of 10 | 0.0032, +1.11, 0.0588 | 0.2328 | 0.0126 |
| full | held-out (100 to 120) | as run (MLES with the step, ECPG without) | -5.13 / -35.56 / 4 of 30 | 75.67 / 16.75 / 2 of 10 | 0.0217, +0.68, 0.6287 | 192.00 / 244.10 / 8 of 10 | 0.0003, +1.62, 0.0002 |  | |
| full | held-out (100 to 120) | both with the step | -3.52 / -38.82 / 4 of 30 | 75.67 / 16.75 / 2 of 10 | 0.0169, +0.65, 0.6287 | 192.00 / 244.10 / 8 of 10 | 0.0005, +1.57, 0.0002 |  | |
| full | held-out (100 to 120) | both without the step | -5.13 / -35.56 / 4 of 30 | 77.87 / 15.28 / 4 of 10 | 0.0324, +0.68, 0.0894 | 193.34 / 252.07 / 8 of 10 | 0.0003, +1.62, 0.0002 |  | |

The planned tests of the comparison use the published ECPG scores, which exist without the step only. With them, on the evaluation seeds:

| Budget | MLES programs | Holm A | Holm B |
|---|---|--:|--:|
| matched | with the step (the planned tests) | 0.0651 | 0.0084 |
| matched | without the step | 0.5847 | 0.0364 |
| full | with the step (the planned tests) | 0.0551 | 0.0031 |
| full | without the step | 0.2841 | 0.0154 |

## 4. Counting the reward of the step, or not

The MLES runs counted the reward of the no-op step; the authors' task does not. Same episodes, the two ways of counting, against the published ECPG scores on the evaluation seeds:

| Budget | Counting | Mean of the run scores, A | Mean of the run scores, B | Holm A | Holm B |
|---|---|--:|--:|--:|--:|
| matched | reward counted (as run) | 178.20 | 217.15 | 0.0651 | 0.0084 |
| matched | reward left out (authors' task) | 178.34 | 217.15 | 0.0551 | 0.0093 |
| full | reward counted (as run) | 181.71 | 222.34 | 0.0551 | 0.0031 |
| full | reward left out (authors' task) | 182.37 | 222.70 | 0.0551 | 0.0028 |

## 5. Condition B against condition A on the held-out seeds

| Budget | Evaluator | A, runs at the success level | B, runs at the success level | Fisher p | Mann-Whitney p on the run scores |
|---|---|--:|--:|--:|--:|
| matched | with the step (as run) | 1 of 10 | 6 of 10 | 0.057 | 0.241 |
| matched | without the step | 4 of 10 | 5 of 10 | 1.000 | 0.345 |
| full | with the step (as run) | 2 of 10 | 8 of 10 | 0.023 | 0.064 |
| full | without the step | 4 of 10 | 8 of 10 | 0.170 | 0.031 |

On the evaluation seeds, as run, matched budget: Mann-Whitney p = 0.345 between the two conditions.

## 6. A random sample of the programs the MLES runs evaluated

40 programs per run, drawn without regard to their score among the distinct programs with a score in the first 600 evaluation records (800 programs; generator seed 20261206). Largest difference between the returns with the step on the evaluation seeds and the returns the runs stored: 0. Change = without the step minus with it.

| Seeds | Condition | Programs | Mean change of the score | Programs lower / higher / same | Wilcoxon p | Mean change of the mean return | Wilcoxon p |
|---|---|--:|--:|--:|--:|--:|--:|
| evaluation (42 to 62) | A | 400 | -12.37 | 220 / 143 / 37 | <0.0001 | -27.85 | <0.0001 |
| evaluation (42 to 62) | B | 400 | -5.15 | 193 / 128 / 79 | <0.0001 | -36.17 | <0.0001 |
| evaluation (42 to 62) | A and B | 800 | -8.76 | 413 / 271 / 116 | <0.0001 | -32.01 | <0.0001 |
| held-out (100 to 120) | A | 400 | +1.77 | 203 / 149 / 48 | 0.0020 | -18.52 | <0.0001 |
| held-out (100 to 120) | B | 400 | -6.45 | 195 / 125 / 80 | 0.0004 | -5.73 | <0.0001 |
| held-out (100 to 120) | A and B | 800 | -2.34 | 398 / 274 / 128 | <0.0001 | -12.12 | <0.0001 |

## What is not measured

Each search ran under its own evaluator. Whether the step changes what a search finds would need new runs. The numbers above are for the programs the runs produced.
