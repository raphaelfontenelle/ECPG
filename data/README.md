# Data

Numerical records behind the results reported in the thesis. Every file is raw
enough that the published statistics can be recomputed from it.

## The LangProp-like baseline: `langprop_runs/`, `langprop_job_logs.csv`, `langprop_results.json`, `langprop_comparison.md`

The baseline ran 30 times per environment on Pendulum-v1, Swimmer-v5 and
HalfCheetah-v5, from 9 to 13 July 2026: the 90 runs reported in the thesis.

- `langprop_runs/` holds the state file each of the 90 run folders ended with
  (`checkpoints/experiment_state.json`, unchanged), named after the folder:
  `<environment>_langprop_run<NN>_<start time>.json`. A state file has the
  score of every entry of the history of the run, the best score, the code of
  the best policy and the settings of the run. The prompts and the intermediate
  policies are not in the repository.
- `langprop_job_logs.csv` gives, per run, counts read from its job log on the
  cluster: initial policies scored and not valid, and refinement steps that were
  scored, that returned a rewrite that is not valid, and whose LLM call failed.
  The logs are not in the repository, so these counts can be read here but not
  rebuilt from here. In every run they agree with the state file: the three
  kinds of refinement steps add up to 200, and the history has one entry per
  initial policy scored, per refinement scored and per rewrite that is not
  valid.
- `langprop_results.json` and `langprop_comparison.md` are written by
  `src/analyze_langprop.py` from the two items above and `results_30runs.json`:
  the baseline next to the ECPG and PPO series, the tests, the runs above the
  score levels the text uses, the plateau analysis, the counts of calls and the
  hours per run. The copies in the repository were built with numpy 2.5.3 and
  scipy 1.18.1.

What the run directory held when the state files were collected (7 December
2026): 120 run folders. Ninety are the runs above, each of them the only folder
of its environment and run number that has a state file. One is a smoke test
(run 99: 3 initial policies and 15 steps). Twenty-nine are empty folders left
by submissions that stopped before writing anything (five of them had been set
apart in a `_partial/` folder). The selection rule of the analysis, described
in the header of the script, therefore had nothing to choose between.

Hours of a run: from the start time in its folder name to the time written in
its state file, which is the newest file of the folder to within two seconds.
Each run had one GPU. The 90 runs took 107.9 hours in sum, from 0.14 to 12.32
hours per run; the medians per environment are 0.20, 0.87 and 0.70 hours.

What changed in these files in December 2026:

- `langprop_comparison.md` was, until then, the table of an earlier stage with
  10 runs per environment (baseline means -651.80, 35.96 and 418.54). It is now
  the table of the 30 runs.
- `langprop_results.json` already held the 30 runs. Its 95% intervals were
  computed with a rounded Student's t (2.045) and now use the exact value (for
  example 135.64 where the file had 135.62). No other number of the file
  changed; the entries `calls`, `hours` and `runs_above_level` are new.
- `src/analyze_langprop.py` was the script of the 10-run stage. The 30-run
  numbers had been made by a later version that was not published; the script
  now in the repository has the rule of that version and reads the state files
  from `langprop_runs/`.
- `src/langprop_baseline.py` is the file that ran, except for three lines of
  the usage text in its header (paths and the name of a cluster node).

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
