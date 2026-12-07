# ECPG: Evolutionary Code Policy Generation

ECPG is an evolutionary system that uses Large Language Models to generate and
iteratively refine executable Python control-policy code for continuous and
discrete control tasks (Gymnasium / MuJoCo). Instead of training network
weights, ECPG evolves the *source code* of the controller: each candidate is a
readable policy that can be inspected, diagnosed, and edited by hand.

## Architecture

`main.py` orchestrates a generational loop. For a chosen environment,
`env_scraper` introspects the observation/action spaces and builds the prompt
context; the LLM layer (`llm_manager`, `llm_factory`, `ollama_wrapper`,
`local_llm_wrapper`) generates policy code with a code model
(`qwen3-coder:30b`) and, optionally, analyzes rendered rollout video with a
vision model (`qwen3-vl:8b`) through `video_analyzer`. Each candidate is run by
`executor` and scored by `metrics_calculator` over 21 deterministic evaluation
episodes (median-based). `evolution` drives selection, elitism, aggressive
mutation, and up to *N* per-individual refinement iterations, while
`checkpoint_manager` and `logger` persist progress and `reporter` /
`report_generator` produce figures and reports. The LLM backend is pluggable:
the default is a fully local Ollama setup, with optional cloud providers
(Anthropic, OpenAI, Gemini) selectable via CLI or the interactive menu.

## Demonstrations

Best policies discovered by ECPG (median of 21 deterministic episodes):

### Pendulum-v1 (best median: -122.61)
https://github.com/user-attachments/assets/fef8d610-8304-47bd-9333-62c6a2b6a96e

### Reacher-v5 (best median: -5.43)
https://github.com/user-attachments/assets/f38d4647-3677-4588-a346-57740f4cd01a

### Swimmer-v5 (best median: 356.70)
https://github.com/user-attachments/assets/96495990-4da7-423d-a206-7fb7a0ade89f

### HalfCheetah-v5 (best median: 2855.76)
https://github.com/user-attachments/assets/2c239ab6-adfb-452f-abaa-40f634ca818c

## Installation

Requires Python 3.11+, [Ollama](https://ollama.com), and (for Box2D
environments such as LunarLander) SWIG + Box2D from conda-forge.

```bash
# 1. Create and activate the environment
conda create -n ecpg python=3.11 -y
conda activate ecpg

# 2. Box2D toolchain (needed for LunarLander / BipedalWalker)
conda install -c conda-forge swig box2d-py -y

# 3. Python dependencies
pip install -r requirements.txt

# 4. Local LLM backend (default configuration)
#    Install Ollama from https://ollama.com, then pull the models:
ollama pull qwen3-coder:30b     # code generation
ollama pull qwen3-vl:8b         # rollout-video analysis

# 5. Optional: cloud LLM keys (only if you switch away from Ollama)
cp .env.example .env            # then fill in the keys you need
```

By default the system talks to Ollama at `http://localhost:11434`; override with
the `OLLAMA_HOST` environment variable. The active LLM preset is set in
`src/config.py` (`VIDEO_ANALYSIS_LLM_*` / `CODE_GENERATION_LLM_*`).

## Running

Run everything from the repository root.

```bash
# Interactive: pick environment and LLM from menus
python src/main.py

# Non-interactive: specify environment and options
python src/main.py --env Pendulum-v1 --generations 30 --population 21
```

Supported environments include `Pendulum-v1`, `Swimmer-v5`, `HalfCheetah-v5`,
`Reacher-v5`, `LunarLander-v3`, `Ant-v5`, `CartPole-v1`, and `BipedalWalker-v3`.
Run artifacts are written under `outputs/<run_id>/` (git-ignored).

A SLURM launcher is provided in `scripts/run_ecpg.sh` (set `--nodelist` and the
conda activation path for your cluster).

## Reproducing the experiments

All commands are run from the repository root.

| Experiment | Command |
|---|---|
| Main study (30 runs, 30 gen, maxiter 3) | `python scripts/run_30gen_maxiter3_study_v3.py --part <N>` |
| Ablation study | `python scripts/run_ablation_study.py [--env <Env>] [--dry-run]` |
| Extended evaluation (new environments, 10 runs) | `python scripts/run_ablation_new_envs_10runs.py [--env <Env>]` |
| PPO baselines | `python scripts/generate_ppo_baseline.py` |
| LangProp baseline | `python src/langprop_baseline.py --env Swimmer-v5 --run 1` |

Analysis and reporting:

```bash
# Aggregate raw run data into data/results_30runs.{md,json}
python scripts/extract_all_data_30runs.py

# ECPG vs LangProp statistics -> data/langprop_comparison.md + langprop_results.json
python src/analyze_langprop.py

# Ablation report and aggregated plots
python scripts/generate_ablation_report_10runs.py --input ablation_studies
python scripts/generate_aggregated_plots.py --input ablation_studies --output plots
```

## Interpretability demo

`demo/pendulum_demo.py` is a self-contained worked example: it loads the thesis
best-median Pendulum policy, reports its baseline, diagnoses the hardest seeds,
and applies single-line edits to test hypotheses drawn from reading the code.

```bash
pip install gymnasium
python demo/pendulum_demo.py
```

## Comparison with MLES

`mles_comparison/` holds the comparison of ECPG with MLES (Multimodal
LLM-Assisted Evolutionary Search for Programmatic Control Policies, Hu et al.,
ICLR 2026): the code that runs the authors' MLES with the ECPG fitness and
evaluation seeds, the per-run records of the 40 runs, the scripts that rebuild
every table of the comparison from those records, and the checks made
afterwards.
Start with [mles_comparison/README.md](mles_comparison/README.md); the tables
are in `mles_comparison/stats/`.

## Repository structure

```
src/         Core system: main, evolution, executor, env_scraper, config,
             the LLM layer (llm_manager, llm_factory, ollama_wrapper, ...),
             video_analyzer, langprop_baseline, analyze_langprop, reporting
scripts/     Experiment runners and analysis tools
policies/    The five thesis best-median policies (filenames preserved)
data/        Final result artifacts (results_30runs.json, langprop_results.json, ...)
prompts/     Prompt example
demo/        pendulum_demo.py interpretability worked example
mles_comparison/
             Comparison with MLES: code, run records, tables and checks
             (see its README)
```

## Citation

If you use ECPG in your research, please cite the dissertation:

```bibtex
@mastersthesis{fontenelle2026ecpg,
  author = {Raphael Baptista da Silva Fontenelle},
  title  = {Evolutionary Code Policy Generation through Large Language Models},
  school = {Pontif\'icia Universidade Cat\'olica do Rio de Janeiro (PUC-Rio)},
  year   = {2026}
}
```

## License

Released under the MIT License. See [LICENSE](LICENSE).
