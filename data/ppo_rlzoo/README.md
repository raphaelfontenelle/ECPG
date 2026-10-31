# PPO RL Zoo campaign (Swimmer-v5, gamma = 0.9999), n = 30

Per-run records of the tuned-PPO campaign reported in the thesis, referenced in
Section 5.6.1 and Appendix B.

## Files

- `run_NN.json` (NN = 01 to 30): one training run each, with the fields
  `run`, `median` (median of the 21 evaluation episodes), `rewards` (the 21
  episode returns, deterministic policy, seeds 42+i), `train_seconds`,
  `eval_seconds`, and `config`.
- `ppo_rlzoo_summary.json`: aggregate over the 30 run medians, produced by the
  analysis script of the campaign.

## Reproducible statistics

From the 30 files alone: mean 329.91, standard deviation 68.42, 95% confidence
interval +/- 25.55 (Student t, 29 degrees of freedom), minimum 151.33, maximum
359.61, and a median training time of 11.8 minutes per run. Training ran on
CPU.

## Provenance

`PROVENANCE_ppo_baseline.md` records how this configuration was chosen, and
`pilot/` holds the preliminary comparison it refers to: the pilot script with
its four candidate settings, its submission script, and the log of the selected
configuration. The pilot reports a single-model episode mean and is not
comparable to the campaign statistics above; the provenance note explains why.
