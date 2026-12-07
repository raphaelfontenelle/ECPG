# ECPG and MLES scored by the same metric on the same seeds

This folder holds the comparison between **ECPG** (Evolutionary Code Policy
Generation, the system of this repository) and **MLES** (Multimodal
LLM-Assisted Evolutionary Search for Programmatic Control Policies, Hu et al.,
ICLR 2026, arXiv:2508.05433).

It holds the code that runs MLES with the fitness and the evaluation seeds of
ECPG, the per-run records of the campaign, the script that builds every table
of the comparison from those records, and the checks made after the records
were packed. The two sides share the score definition and the seed blocks; each
keeps its own evaluator code, and the differences between the two evaluators
are listed and measured below.

## What was run

| | Condition A (MLES-text) | Condition B (full MLES) |
|---|---|---|
| Model | `qwen3-coder:30b` (the ECPG code model) | `qwen3-vl:32b-instruct` |
| Operators | `e1, e2, m1, m2` | `e1, e2, m1_M, m2_M` (images on the two mutation operators) |
| Parallel requests | 4 | 1 |

- Environments: LunarLander-v3 (episodes of up to 1,000 steps) and Pendulum-v1 (200 steps).
- Ten runs per condition and environment, cold start (no seed population),
  population 16, 4 samplers, 4 evaluators, context of 16,384 tokens.
- Fitness, as in ECPG: the median return of 21 episodes on seeds 42 to 62, raw
  Gymnasium reward. The score of a run is the best median it reached.
- Budget: the sample budget given to MLES is the number of code versions an
  ECPG run may evaluate in the same environment, 720 for LunarLander-v3 and
  1,890 for Pendulum-v1. These are nominal targets: a run stops when the
  samples registered by MLES reach the budget, and the runs ended with 719 to
  722 and 1,888 to 1,890 evaluation records (`stats/text_numbers.md`,
  section 1).
- Held-out check: the best program of every run is re-evaluated on seeds 100 to
  120, which the search never sees.

## The MLES code

The search itself is the authors' code, unchanged:
<https://github.com/QingL2000/MLES> (MIT licence) at commit
`acda6457adb30c6204884648496fb04115083fa1` (8 March 2026). Every file under
`overlay/` is an addition at a new path; no file of the authors is replaced.

```bash
git clone https://github.com/QingL2000/MLES.git
cd MLES
git checkout acda6457adb30c6204884648496fb04115083fa1
cp -r /path/to/ECPG/mles_comparison/overlay/. .
```

Then set up the Python environment as the authors describe. The campaign ran
with Python 3.11.16, gymnasium 1.3.0, numpy 1.26.4 and Ollama 0.13.0; the
complete package list and the digests of the model files are under
`results/environment/`.

## Files under `overlay/`

| File | Purpose |
|---|---|
| `llm4ad/task/machine_learning/lunar_lander_ecpg/` | LunarLander-v3 evaluator and prompt template with the ECPG fitness and seeds |
| `llm4ad/task/machine_learning/pendulum_ecpg/` | Pendulum-v1 evaluator and prompt template with the ECPG fitness and seeds |
| `llm4ad/tools/llm/ollama_chat.py` | Ollama provider that passes the `messages` of the MLES operators to `/api/chat`, refuses to send images to a model without vision, and logs every call |
| `example/mles_ecpg/run_ecpg.py` | One MLES run with the ECPG fitness, seeds and budget; writes `run_meta.json`, `evaluations.jsonl`, `programs/` and `run_done.json` |
| `example/mles_ecpg/campaign_job.sh` | One SLURM job: starts Ollama on its GPU and makes a series of runs of one condition and environment; completed runs are skipped |
| `example/mles_ecpg/thought_rule.py` | Optional rule that accepts a `{thought}` written over several lines |
| `example/mles_ecpg/operator_label.py` | Names the MLES operator behind each LLM call in the call log |
| `example/mles_ecpg/parse_doctor.py` | Follows every logged LLM call of a run to its end and reports, per operator, where samples are lost |
| `example/mles_ecpg/selftest.py` | Offline self-test of the two evaluators, without LLM or GPU |
| `example/mles_ecpg/heldout_eval.py` | Re-evaluates the best program of every completed run on the evaluation seeds and on the held-out seeds; `--cap` reads each run at a smaller budget |
| `example/mles_ecpg/ecpg_heldout_eval.py` | The same two seed blocks for the best policy of each published ECPG run, with the episode loop of the ECPG executor |
| `example/mles_ecpg/ecpg_selection_replay.py` | Replays the rule that selected the 30 ECPG runs of each configuration and lists what it kept and left out |
| `example/mles_ecpg/pack_public_results.py` | Collects the per-run records, the analysis files and the environment description into one pack |
| `example/mles_ecpg/thought_rule_rates.py` | Sorts every stored answer of the counted runs by the form of its `{thought}` (one line, several lines, none) with the authors' own parser, and reports what the several-line rule kept |
| `example/mles_ecpg/heuristic_noop_check.py` | Scores the heuristic controller of the authors' moon-lander template on the evaluation seeds, with and without the no-op step of the LunarLander evaluator |
| `example/mles_ecpg/ecpg_published_cost.py` | Wall-clock time and prompt files (LLM calls) of the published ECPG runs only, the 30 folders per configuration that the selection replay lists; with `--models` also the quantization and sampling parameters of the model files |
| `example/mles_ecpg/context_window_check.py` | The context window of the calls: the request code of the ECPG campaigns and what their job logs print, the token counts of the MLES call logs, the largest ECPG prompts counted in tokens by the code model, and one vision request per environment with and without a context option |
| `example/mles_ecpg/prompt_sizes_check.py` | The size of every prompt file of the published ECPG runs, a sample of them counted in tokens, the history of the request code, the time of the first prompt of every run, and the context the server gives when a request sets none |
| `example/mles_ecpg/launch_runs.sh`, `run_lunar_lander.py`, `start_ollama.sh` | Earlier launchers, kept for the record; the campaign used `campaign_job.sh` and `run_ecpg.py` |

## Running

From the root of the MLES checkout, with the environment active:

```bash
# evaluators only, no LLM
python3 example/mles_ecpg/selftest.py

# one run of each condition (Ollama serving on port 11434)
python3 example/mles_ecpg/run_ecpg.py --env Pendulum-v1 --run 1 --model qwen3-coder:30b \
    --operators e1,e2,m1,m2 --thought-multiline --ollama-url http://localhost:11434
python3 example/mles_ecpg/run_ecpg.py --env Pendulum-v1 --run 1 --model qwen3-vl:32b-instruct \
    --operators e1,e2,m1_M,m2_M --thought-multiline --ollama-url http://localhost:11434

# the campaign, one job per GPU (see the header of campaign_job.sh)
sbatch --gres=gpu:1 example/mles_ecpg/campaign_job.sh B Pendulum-v1 1 10

# afterwards
python3 example/mles_ecpg/heldout_eval.py
python3 example/mles_ecpg/heldout_eval.py --cap LunarLander-v3=600 Pendulum-v1=1677

# checks: the first reads the call logs of the runs, the second needs only the checkout
python3 example/mles_ecpg/thought_rule_rates.py
python3 example/mles_ecpg/heuristic_noop_check.py

# cost of the published ECPG runs: reads the ECPG run folders
python3 example/mles_ecpg/ecpg_published_cost.py --models /path/to/ollama/models
```

`ecpg_heldout_eval.py` and `ecpg_selection_replay.py` read the run folders of
ECPG, which are not in this repository (they are too large for it).

## Differences from MLES as released

These are declared in the paper.

1. **Evaluation.** The task evaluation of MLES is replaced by the ECPG one:
   median of 21 seeded episodes, raw Gymnasium reward, full-length episodes.
   The original moon-lander task cuts episodes at 200 steps and reweights the
   reward; the original pendulum task uses unseeded resets, five episodes and
   an error-based fitness.
2. **Templates.** The LunarLander template keeps the authors' signature,
   docstring and task description but not the heuristic controller they ship as
   the example body, which already scores a median of 266.4 in this
   evaluator (`stats/checks.md`, section 2). The Pendulum template is the
   authors' function under a preface of `math` and `numpy` imports; names the
   preface misses are supplied by a safety net and recorded per evaluation.
3. **Provider.** `ollama_chat.py` in place of the stock Ollama provider, which
   ignores the `messages` that four of the operators send. Sampling parameters
   are the model defaults; only the context size is set.
4. **Thought format.** `--thought-multiline` was on in every campaign run: an
   answer whose `{thought}` spans several lines is accepted. MLES as released
   discards such an answer, code included. Of the 52,318 answers the campaign
   accepted, 27,960 (53.4%) had such a thought (`stats/checks.md`, section 1).
5. **Start and stop.** Cold start, and a stop on the number of registered
   samples; the number of LLM calls actually made is reported per run.

The LunarLander evaluator differs from the ECPG executor in three ways. It
keeps the single no-op step that the original MLES task takes before the policy
acts, and it counts the reward of that step, which the original task leaves out
of the sum. It fails an evaluation when the program returns an invalid action,
where the ECPG executor clips the action. And it seeds the random generators
before every episode, which the ECPG executor does not do.

The step was measured afterwards (`stats/noop_step.md`). On the heuristic
controller of point 2 it moves the median from 263.33 to 266.42 and changes the
side of the 200 level for three of the 21 episodes (`stats/checks.md`,
section 2). On the compared programs: the best programs of the MLES runs were
run again without the step and the best ECPG policies with it. Under either
evaluator, condition B stays ahead of ECPG on both seed blocks; the result for
condition A depends on the evaluator chosen. None of the best MLES programs
draws random numbers or returned an invalid action, so the other two
differences cannot change an MLES score. On the ECPG side they were measured
on the 60 best policies (`stats/text_numbers.md`, section 5): none returned an
action that the MLES-side evaluator would refuse; 13 mention `random` and 8 of
them draw numbers that reach the action; with the generators seeded before
every episode, as on the MLES side, the group means move by less than one
point and no test of the comparison changes its outcome. Whether the step or
these rules change what a search finds was not measured.

## Settings

The files ran with folder paths of the cluster used for the campaign as
defaults. Those defaults are now options, read from the environment:

| Variable | Read by | Default |
|---|---|---|
| `MLES_REPO` | `campaign_job.sh` | the directory the job was submitted from |
| `OLLAMA_BIN` | `campaign_job.sh`, `start_ollama.sh`, `pack_public_results.py` | `ollama`, found on the `PATH` |
| `OLLAMA_MODELS` | the same three | Ollama's own model store |
| `OLLAMA_PORT` | `campaign_job.sh` | derived from the job number |
| `CONDA_SH`, `CONDA_ENV` | `campaign_job.sh` | no activation: the job runs in the environment it was submitted from; with `CONDA_SH` set it activates `CONDA_ENV` (default `llm4ad_mles`) |
| `OLLAMA_LOG_DIR` | `start_ollama.sh` | the current directory |
| `ECPG_OUTPUTS` | `ecpg_heldout_eval.py`, `ecpg_selection_replay.py` | `./outputs` |

Nothing else changed between the files as they ran and the files here: the
difference is the commit "Replace cluster-specific defaults with options".

## Results

Everything under `results/` was collected on the cluster by
`pack_public_results.py` and is byte-identical to what it wrote there;
`results/MANIFEST.json` lists every file with its size and SHA-256.

| Path | Content |
|---|---|
| `results/mles_runs.csv` | One line per completed run folder: 40 counted runs and one that is not counted (see below), with the best score at the full and at the matched budget, the LLM calls and the hours |
| `results/mles/<condition>/<environment>/<run folder>/` | `run_meta.json` and `run_done.json` as written by the run; `evaluations.jsonl.gz`, every evaluated program with its 21 returns; `programs.tar.gz`, every distinct program; `best_program.py`; `best_program_first_<N>_records.py`, the best program at the matched budget |
| `results/mles_folders_not_completed.csv` | The seven folders of interrupted runs, which were restarted from zero and are not used |
| `results/analysis/heldout_*.json` | The best program of every run re-evaluated on seeds 42 to 62 and 100 to 120; `heldout_cap_*` is the same at the matched budget |
| `results/analysis/ecpg_heldout_*.json` | The best policy of each of the 30 published ECPG `prop` runs per environment, re-evaluated on the same two seed blocks |
| `results/analysis/ecpg_selection_replay_*.json` | The rule that selected the 30 ECPG runs of each configuration, replayed on the run folders, with the list of the folders it keeps |
| `results/ecpg/prop_best_policies/` and `prop_runs.csv` | Those 60 ECPG policies as files, and their scores |
| `results/environment/` | Package list of the environment, version of the MLES code, Ollama version, digests and dates of the model files |

Counting rule: a run counts when its folder holds a `run_done.json` with status
`completed`; when a run number has more than one completed folder, the one that
started first counts. Condition B, Pendulum-v1, run 6 was made twice; the second
folder is in the pack and marked as not counted.

Matched budget: the ECPG runs generated on average 600 (LunarLander-v3) and
1,677 (Pendulum-v1) code versions, fewer than the 720 and 1,890 samples given to
MLES. The matched reading takes the best program among the first 600 or 1,677
evaluation records of each MLES run.

The files are the raw records. A few of them carry folder paths of the cluster
(the analysis files, `MANIFEST.json`, `environment.json`, and error messages in
three record files); they contain no address, account or key.

## Checks made after the pack

The result files below were written after the pack was built. They are under
`checks/`, outside `results/`, so that `results/` stays exactly what
`MANIFEST.json` lists. The first three and the two pairs on the context window
were written on the cluster; their scripts are under `overlay/` as they ran.
The four that follow the first three were written on another machine from the
`policies/` folder of this repository; their scripts are under `ecpg_checks/`.
The two `noop_step` files, `pendulum_starts` and `seeding_check` were made from
`results/` alone; their scripts are under `evaluator_checks/`.

| Path | Content |
|---|---|
| `checks/thought_rule_rates_20261206_125818.json` | Every answer the 40 counted runs received, sorted by the form of its `{thought}`, per run, per condition and environment and per operator; for each run, whether the answers that held its best program had a one-line or a several-line thought, at the full and at the matched budget |
| `checks/heuristic_noop_check_20261206_145717.json` | The 21 returns of the heuristic controller of the authors' moon-lander template on seeds 42 to 62: with the campaign evaluator, and with a copy of its episode loop with and without the no-op step |
| `checks/ecpg_published_cost_20261206_161219.json` and `.out` | For each of the 780 published ECPG run folders: hours from start to newest file (and to the last checkpoint) and prompt files by type; the `.out` file is the printed output of the job and also holds the library versions of the environment of the ECPG campaigns |
| `checks/reacher_draws_20261206.json` | Block medians of the best Reacher-v5 policy for 200 draws of its random term, for NumPy seed 42 and without the term |
| `checks/pendulum_benchmark_20261206.json` | The best Pendulum-v1 policy and a dynamic-programming benchmark on the evaluation seeds and on seeds 1000 to 2049, episode by episode, for two grids |
| `checks/best_policies_mujoco_3.14.0_20261206.json`, `checks/best_policies_mujoco_3.3.7_20261206.json` | The five best ECPG policies on both seed blocks under two versions of the physics engine |
| `checks/noop_step_best_20261206.json` | LunarLander-v3, both seed blocks, every return: the best program of each MLES run (full and matched budget) with the no-op step, without it, and with the step but the first previous state repeated; the best policy of each of the 30 ECPG runs without the step and with it |
| `checks/noop_step_sample_20261206.json` | The same two seed blocks, with and without the step, for 800 programs drawn at random from those the MLES LunarLander-v3 runs evaluated (40 per run) |
| `checks/context_window_check_20261206_215724.json` and `checks/context_window_check_5267.out` | The lines of the request code of the ECPG campaigns that set the context and sample the video frames; what the job logs of the campaigns print about the vision path; the model-server logs kept on disk; prompt tokens of every MLES call; the largest ECPG code prompts of each environment counted in tokens; one vision request per environment with 16,384, with 8,192 and with no context option; the `.out` file is the printed output of the job |
| `checks/prompt_sizes_check_20261206_222604.json` and `checks/prompt_sizes_check_5268.out` | The 653,645 code prompts of the 780 published ECPG runs by size (1 kB histograms per environment, configuration and type, also for prompt plus answer); 232 of them counted in tokens, with every file of 28 kB or more; the history of `ollama_wrapper.py`; first and last prompt of every run; the context the server gives each model when a request sets none |
| `checks/pendulum_starts_20261207.json` | Pendulum-v1: the initial angle of each seed of both blocks, and the stored episode returns of ECPG prop and of each MLES condition above the success level, for the starts up to 2.1 rad and above it |
| `checks/seeding_check_20261207.json` | The best policy of each of the 60 published ECPG prop runs on both seed blocks, every return: with the loop of the comparison, with the generators seeded before every episode as on the MLES side, and, for the 13 policies that mention `random`, with the generators seeded once with 0 to 9; the count of the actions outside the valid range |

`thought_rule_rates.py` reads the call log of each run (`llm_calls.jsonl`, every
prompt and answer, about 400 MB for the campaign). The call logs are not in the
pack and not in this repository; they are archived outside it. The counts can
therefore be read here but not rebuilt from here. `heuristic_noop_check.py`
needs only the MLES checkout with the overlay and can be run again by anyone.

The first file carries the campaign folder path of the cluster and the second
the name of the compute node; the cost files carry the folder paths of the run
folders and of the model store. The context-window files carry the same folder
paths, the names of the launch scripts of the campaigns with the lines that
start the model server (local addresses and ports only), and the subject lines
of nine commits of the campaign code. None holds an address of the cluster, an
account or a key.

### Checks of the ECPG study

`ecpg_published_cost.py` reads the ECPG run folders, which are not in this
repository, so its numbers can be read here but not rebuilt from here. The
GPU-hour total of the paper is the sum, over configurations, of the median
hours per run times 30, with the Swimmer-v5 pod_rep time taken at the prop
value; `stats/checks.md` shows each step.

`context_window_check.py` and `prompt_sizes_check.py` read the code folder and
the run folders of the ECPG campaigns and the call logs of the MLES runs, and
ask the model server of the cluster to count tokens; none of this is in the
repository, so their numbers can be read here but not rebuilt from here.
`stats/context_window.md` shows what follows from the two result files: every
request of the ECPG campaigns, with or without images, asks for a context of
8,192 tokens; the vision model receives 10 frames spread over the whole video;
23 of the 653,645 code prompts were counted above the window (about 25
estimated), none of them in the two configurations compared with MLES; no MLES
call reached its window of 16,384; and four published runs were made before
the context option existed, without which the affected contrasts of the
ablation are unchanged in substance.

The scripts under `ecpg_checks/` need only the `policies/` folder at the root
of this repository, which holds the five best policies, and can be run again by
anyone:

```bash
cd mles_comparison
python3 ecpg_checks/best_policies.py      --out checks/best_policies_<label>.json
python3 ecpg_checks/reacher_draws.py      --out checks/reacher_draws_<date>.json
python3 ecpg_checks/pendulum_benchmark.py --out checks/pendulum_benchmark_<date>.json --fine
```

`--ecpg <folder>` points them at another copy of the repository.

They need gymnasium, mujoco, Box2D and numpy. The files in `checks/` were made
with Python 3.13, gymnasium 1.0.0, numpy 2.4.4, mujoco 3.14.0 and Box2D 2.3.10,
and the second `best_policies` file with gymnasium 1.2.2 and mujoco 3.3.7.
`pendulum_benchmark.py` is a second implementation of the benchmark of the
thesis, written from its description; it gives -121.50 and -138.70 where the
thesis and the paper give -121.52 and -138.72.

### Checks of the evaluator

The scripts under `evaluator_checks/` read only `results/` and can be run again
by anyone, without a model or a GPU:

```bash
pip install "gymnasium==1.3.0" "numpy==1.26.4" "Box2D==2.3.10"
python3 evaluator_checks/noop_step_best.py   --out checks/noop_step_best_<date>.json
python3 evaluator_checks/noop_step_sample.py --out checks/noop_step_sample_<date>.json
python3 evaluator_checks/pendulum_starts.py  --out checks/pendulum_starts_<date>.json
python3 evaluator_checks/seeding_check.py    --out checks/seeding_check_<date>.json
```

`loops.py` holds a copy of the episode loop of each evaluator, with the no-op
step as an option. The two `noop_step` scripts first check that the copy gives
the returns stored in `results/` (the MLES programs with the step, the ECPG
policies without it) and stop when it does not; with the three versions above,
which are those of the comparison, the returns are equal to the last digit. The
first script takes about half a minute and the second about five minutes on two
cores. `pendulum_starts.py` runs no policy: it reads the initial angle of each
seed from the environment and splits the stored returns by it.
`seeding_check.py` runs the 60 ECPG policies with a copy of the loop of the
comparison, once as compared and once with the generators seeded before every
episode, and counts the actions outside the valid range; it takes about one
minute on two cores. It makes the same check against the stored returns on
LunarLander-v3. On Pendulum-v1 the machine that made the file reproduced the
stored returns only approximately with the same three versions (in the last
digits for most policies, by more for the policies that never settle); the two
seeding rules are therefore compared on returns computed in the same run.

## Tables

```bash
pip install -r stats/requirements.txt
python3 stats/build_tables.py
python3 stats/build_checks.py
python3 stats/build_noop_step.py
python3 stats/build_context_window.py
python3 stats/build_text_numbers.py
```

reads only `results/` and writes `stats/tables.md` and `stats/tables.json`: cost
per condition, each MLES condition against ECPG `prop` on both seed blocks at
the matched and at the full budget (Mann-Whitney U, Cohen's d, Fisher exact
test, Holm correction), the size of each difference, the drop from the
evaluation seeds to the held-out seeds, and what the sample sizes can detect.

The files of `stats/` in the repository were built with Python 3.13.18,
numpy 2.5.3 and scipy 1.18.1, the versions that `stats/requirements.txt` names.
The Wilcoxon signed-rank test of the paired scores is computed by `wilcoxon_p`
of `build_tables.py` and not by the library, because the default method of
`scipy.stats.wilcoxon` is not the same in every version: zero differences are
dropped; the p-value is exact when no difference is zero and none are tied (up
to 50 pairs) and, with zeros or ties, when there are at most 13 pairs;
otherwise it is the normal approximation without continuity correction. That
is the default of SciPy 1.18.1. With numpy 1.26.4 and scipy 1.13.1 the five
`.md` files come out the same and the numbers of `tables.json` agree to ten
digits.

`build_checks.py` reads only `checks/` and writes `stats/checks.md`: the answer
counts by form of the `{thought}`, by operator and by origin of the best
program; the heuristic controller with and without the no-op step, episode by
episode; the hours and LLM calls of the published ECPG runs with the GPU-hour
totals; the draws of the Reacher-v5 random term; the Pendulum-v1 benchmark; and
the five best policies under two MuJoCo versions. It needs only the Python
standard library.

`build_noop_step.py` reads the two `noop_step` files of `checks/` and, for the
scores of the comparison, `results/`, and writes `stats/noop_step.md`: what the
no-op step is worth for a program, each MLES condition against ECPG with the
step for both and without it for both, the two ways of counting the reward of
the step, condition B against condition A, and the random sample. It needs
numpy and scipy.

`build_context_window.py` reads the two context-window files of `checks/` and
the selection replay of `results/analysis/`, and writes
`stats/context_window.md`: the request code and the frame sampler, the vision
requests in tokens, the MLES calls against 16,384, the ECPG prompts against
8,192 with the list of those counted above it, the default context of the
server, and the four runs older than the context option with the contrasts of
the ablation with and without them. It needs numpy and scipy.

`build_text_numbers.py` reads `results/`, the cost file and the
`pendulum_starts` file of `checks/`, and writes `stats/text_numbers.md`:
numbers that the paper gives in its running text and that no other table file
prints (candidate programs and LLM calls per run, the evaluation records with a
score within the record cutoff, the pooled success-rate test on Pendulum-v1,
the drop on unseen seeds at the matched budget, the Pendulum-v1 returns by
initial angle, and the ECPG policies under the seeding rule and the action rule
of the MLES-side evaluators). It also reads the `seeding_check` file of
`checks/`. It needs numpy and scipy.

## Licence and credit

The files of this folder are released under the MIT licence of the repository
(see `LICENSE` at its root). MLES is the work of its authors and is distributed
by them under its own MIT licence; it is not copied here.
