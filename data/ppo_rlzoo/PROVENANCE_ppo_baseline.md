# Provenance of the PPO baseline configuration (Swimmer-v5)

This note records how the PPO baseline configuration reported in the thesis was
chosen, which artifacts document each step, and which claims each artifact does
and does not support. Every number below was either read from the archived
files or recomputed from the raw per-run records; nothing is estimated.

## Artifacts

| File | Role | Status |
|---|---|---|
| `pilot/test_ppo_swimmer.py` | Pilot script; declares four candidate configurations and evaluates each after training | Archived |
| `pilot/test_ppo_swimmer_slurm.sh` | Submission script for the pilot; runs `config_4` on node lvci-06 | Archived |
| `pilot/ppo_swim_1158.log` | Pilot output, 8 January 2026; the only surviving pilot log | Archived |
| `submit_ppo_rlzoo_30.sh` | Submission script for the 30-run campaign reported in the thesis | In the repository root scripts |
| `run_01.json` to `run_30.json` (this directory) | Per-run records of the campaign: 21 returns, median, timings, configuration label | Archived |

## Decision chain

1. **Pilot.** Four configurations were declared in `pilot/test_ppo_swimmer.py`:
   `config_1` "Original (baseline)" (3M timesteps, [512, 512], learning rate
   1e-4, gamma 0.99, 8 environments); `config_2` "More timesteps, smaller
   network" (5M timesteps, [256, 256], learning rate 3e-4); `config_3` "No
   VecNormalize" (as `config_2`, without observation normalization); and
   `config_4` "RL Zoo style" (1M timesteps, [64, 64], learning rate 1e-3,
   gamma 0.9999, 2048 steps, batch size 32, 10 epochs, clip range 0.1, GAE
   lambda 0.95, entropy coefficient 0, one environment, with observation and
   reward normalization).
2. **Selection.** `config_4` was selected and run through
   `pilot/test_ppo_swimmer_slurm.sh`. Its pilot result, recorded in
   `pilot/ppo_swim_1158.log`, is **355.76 +/- 1.49**.
3. **Campaign.** The selected configuration was carried into
   `run_ppo_swimmer_rlzoo.py` and submitted 30 times by
   `submit_ppo_rlzoo_30.sh`. These 30 runs are the results reported in the
   thesis.

## The pilot number and the campaign number measure different quantities

| | Pilot (`pilot/test_ppo_swimmer.py`) | Campaign (`run_ppo_swimmer_rlzoo.py`) |
|---|---|---|
| Unit | Mean over 21 episodes of **one** trained model | Median over 21 episodes, aggregated over **30** models |
| Seeds | Unseeded | Deterministic, seeds 42+i (thesis protocol) |
| Action selection | `evaluate_policy` defaults | `predict(deterministic=True)` |
| Reported value | 355.76 +/- 1.49 | Mean of 30 medians: 329.91 |

The pilot value is a single-model episode mean and is **not** comparable to the
campaign mean. It falls near the top of the campaign distribution (the largest
of the 30 run medians is 359.61), which is what a single successful training
run is expected to produce.

## What did not survive

Logs for `config_1`, `config_2`, and `config_3` were not found. The only other
recorded pilot figure is a note in the header of `run_ppo_swimmer_rlzoo.py`
stating that the preceding ten-run batch produced a mean of 322.68; that note
is a comment in the source, not a data file. Claims about the three unselected
configurations should therefore be limited to what the pilot script itself
documents, namely which settings were compared.

## Verification record (24 September 2026)

The 30 per-run records were reprocessed from the raw returns, independently of
the summary produced at the time:

- 30 files, runs 1 to 30 with no gaps, exactly 21 returns each, identical
  configuration label (`RL_Zoo_config4_gamma0.9999`) in all of them.
- The median stored in each file matches the median recomputed from its 21
  returns.
- Aggregate statistics recomputed from the 30 medians: mean 329.91, standard
  deviation 68.42, 95% confidence interval +/- 25.55 (Student t, 29 degrees of
  freedom), minimum 151.33, maximum 359.61. All match the reported values.
- Comparison statistics recomputed from raw data: d = +1.175 and p = 2.38e-07
  against ECPG prop; d = +1.208 and p = 1.60e-07 against ECPG pod_rep;
  d = +4.098 and p = 3.02e-11 against default-configured PPO.
- Timings: median training time 11.8 minutes per run (range 11.6 to 12.1),
  median evaluation time 0.07 minutes; the whole campaign took 5.9 CPU-hours.

## Hardware note

The pilot job requested one GPU (`--gres=gpu:1`) and trained on it, which
Stable-Baselines3 warned against for an MLP policy (`pilot/ppo_swim_1158.err`). The
timestamps in the pilot log give 13.35 minutes for one million timesteps on the
GPU, against 11.87 minutes for the same work on CPU in the campaign, so the GPU
run was about 12% slower. The campaign requested no GPU and forces
`device="cpu"` in the runner. Earlier PPO batches (`run_ppo_baseline_10runs.sh`,
`run_ppo_new_envs.sh`, `run_ppo_swimmer_10runs.sh`) also requested one GPU per
job while training on CPU. The GPU-hour total reported for the thesis covers the
ECPG campaigns only and is unaffected.

## Environment

Laboratory environment: Gymnasium 1.2.2, MuJoCo 3.3.7, Stable-Baselines3 under
Python 3.11. Swimmer-v5 results reproduce across MuJoCo versions; note that
HalfCheetah-v5 does not, which is documented separately.

## Reproducing

```bash
# single pilot configuration
python3 pilot/test_ppo_swimmer.py config_4

# one campaign run (writes ppo_rlzoo_results/run_NN.json)
python3 run_ppo_swimmer_rlzoo.py --run 7

# whole campaign, one job per run
bash submit_ppo_rlzoo_30.sh

# aggregate statistics from the per-run records
python3 analyze_ppo_rlzoo.py
```
