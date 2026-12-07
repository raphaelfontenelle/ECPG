# ECPG and MLES: the context window of the calls

Built by `stats/build_context_window.py` from `checks/context_window_check_20261206_215724.json`, `checks/prompt_sizes_check_20261206_222604.json` and `results/analysis/ecpg_selection_replay_20261204_193738.json`. The two check files were written on the cluster of the campaigns (node lvci-03, Ollama 0.13.0, NVIDIA GeForce RTX 4090, 24564 MiB); their printed outputs are `checks/context_window_check_5267.out` and `checks/prompt_sizes_check_5268.out`.

## 1. The request code of the ECPG campaigns and the frames it sends

Lines of the code folder of the campaigns (these five files were last modified on 2025-12-19):

| File | Line | Text |
|---|--:|---|
| `ollama_wrapper.py` | 90 | `def _call_ollama(` |
| `ollama_wrapper.py` | 108 | `"options": {"num_ctx": 8192},` |
| `ollama_wrapper.py` | 122 | `f"{self.host}/api/generate",` |
| `llm_manager.py` | 189 | `def _extract_keyframes_from_video(self, video_path: str, num_frames: int = 5) -> List[str]:` |
| `llm_manager.py` | 213 | `indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)` |
| `llm_manager.py` | 589 | `frames = self._extract_keyframes_from_video(video_path, num_frames=num_frames)` |
| `llm_manager.py` | 623 | `frames = self._extract_keyframes_from_video(video_path, num_frames=num_frames)` |
| `video_frame_extractor.py` | 112 | `start_time = duration * 0.05` |
| `video_frame_extractor.py` | 113 | `end_time = duration * 0.95` |
| `video_frame_extractor.py` | 230 | `def extract_video_frames(` |
| `local_llm_wrapper.py` | 199 | `frame_paths = extract_video_frames(` |
| `config.py` | 77 | `VIDEO_ANALYSIS_LLM_PROVIDER = 'ollama'` |
| `config.py` | 78 | `VIDEO_ANALYSIS_LLM_MODEL = 'qwen3-vl:8b'          # 8B para analise de video (leve, rapido)` |
| `config.py` | 79 | `CODE_GENERATION_LLM_PROVIDER = 'ollama'` |
| `config.py` | 80 | `CODE_GENERATION_LLM_MODEL = 'qwen3-coder:30b'     # 30B especializado em codigo (melhor qualidade)` |
| `config.py` | 123 | `NUM_FRAMES_PER_VIDEO = 10  # Default: 20 frames conforme solicitado pelo orientador` |

Files of the folder with a request line: `ollama_wrapper.py`. Every request is built by `_call_ollama`, with or without images, and carries the context option. `llm_manager.py` samples the frames over the whole video (`np.linspace(0, total_frames - 1, num_frames)`); the sampler from 5% to 95% of the duration is in `video_frame_extractor.py` and is called only from `local_llm_wrapper.py`.

What the text logs of the campaign jobs print about the vision path:

| Line printed by the code | Logs dated 1 December 2025 to 15 May 2026, or inside a run folder | Logs of any other date |
|---|---|---|
| `[HYBRID LLM] Video Analysis:` | `ollama / qwen3-vl:8b` 33 times | `ollama / qwen3-vl:8b` 120 times |
| `[HYBRID LLM] Code Generation:` | `ollama / qwen3-coder:30b` 33 times | `ollama / qwen3-coder:30b` 120 times |
| `[LLM MANAGER] Initializing Ollama with model:` | `qwen3-vl:8b` 60 times, `qwen3-coder:30b` 33 times | `qwen3-vl:8b` 120 times, `qwen3-coder:30b` 120 times |
| `[OllamaLLM] Analyzing` | `10 frames from 1 video(s)` 6,547 times | never |
| `[OllamaLLM] Extracted` | never | never |
| `[FRAME EXTRACTOR]` | never | never |
| `[LOCAL LLM] Using` | never | never |
| `[DUAL-VIDEO]` | `[DUAL-VIDEO]` 4,295 times | never |

Logs found and read: 444 and 400 in the first group, 513 and 400 in the second (the first 3 MB of each file).

## 2. Vision requests in tokens

One request of each environment, sent to `qwen3-vl:8b` with the saved prompt text. No video file is kept in the run folders, so the frames of the run are stand-ins of the render size; the demonstration videos were read. The server counts the tokens of a request (`prompt_eval_count`).

| Environment | Text alone | 10 frames, render size | 10 frames, width 480 | 20 frames | Whole at 8,192 | Context with no option |
|---|--:|--:|--:|--:|---|--:|
| HalfCheetah-v5 | 618 | 2,909 (480x480) | 2,909 | 5,199 | yes | 8,192 |
| LunarLander-v3 | 483 | 2,804 (600x400) | 2,024 | 5,124 | yes | 8,192 |
| Pendulum-v1 | 560 | 3,161 (500x500) | 2,851 | 5,451 | yes | 8,192 |
| Reacher-v5 | 551 | 2,842 (480x480) | 2,842 | 5,132 | yes | 8,192 |
| Swimmer-v5 | 587 | 2,878 (480x480) | 2,878 | 4,568 | yes | 8,192 |

## 3. MLES call logs against the window of 16,384

| Condition | Environment | Run folders | Calls | Prompt tokens: median | 99% | Largest | Largest prompt plus answer | Calls at the limit |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| A | LunarLander-v3 | 10 | 7,535 | 2,089 | 3,754 | 4,475 | 6,191 | 0 |
| A | Pendulum-v1 | 10 | 21,158 | 1,531 | 3,100 | 3,513 | 8,587 | 0 |
| B | LunarLander-v3 | 10 | 7,340 | 2,870 | 5,917 | 6,479 | 10,319 | 0 |
| B | Pendulum-v1 | 11 | 21,199 | 1,683 | 2,951 | 4,253 | 10,438 | 0 |

The largest MLES prompt has 6,479 tokens: every MLES prompt would also fit in a window of 8,192. The folder count includes the run that is not counted in the comparison.

## 4. ECPG code prompts against the window of 8,192

Prompt files of the 780 published runs, by size (a file holds a short header and the prompt):

| Type | Files | 14 kB or more | 20 kB or more | 24 kB or more | 28 kB or more | 50 kB or more | 100 kB or more |
|---|--:|--:|--:|--:|--:|--:|--:|
| `initial_policy` | 763 | 0 | 0 | 0 | 0 | 0 | 0 |
| `variation` | 268,708 | 11,282 | 51 | 5 | 0 | 0 | 0 |
| `aggressive_variation` | 22,681 | 1,268 | 5 | 0 | 0 | 0 | 0 |
| `improve_policy` | 328,951 | 52,227 | 1,770 | 80 | 22 | 2 | 1 |
| `fix_errors` | 32,542 | 1,546 | 152 | 47 | 24 | 5 | 4 |
| all | 653,645 | 66,323 | 1,978 | 132 | 46 | 7 | 5 |

Counted in tokens by `qwen3-coder:30b`: 232 prompts, chosen at random within size classes of 2 kB from 12 kB up. Bytes per token: 3.03 to 5.46, median 3.91 (225 prompts below the limit of the count, which is 16,384).

| Size of the file | Files | Counted | Above the window | Largest count |
|---|--:|--:|--:|--:|
| under 24 kB (classes from 12 kB up) | 143,885 | 137 | 0 | 6,994 |
| 24 to 28 kB | 86 | 49 | 1 | 8,242 |
| 28 kB or more | 46 | 46 | 22 | 16,384 |

Every file of 28 kB or more was counted (46 files). Of the files of 24 to 28 kB, 37 were not counted (1 `variation`, 34 `improve_policy`, 2 `fix_errors`); among the `improve_policy` prompts counted in that range 1 of 24 is above the window. Prompts counted above the window: **23**. Estimate for all prompts (files of each class times the share of its sample that is above): **25 of 653,645** (0.004%).

| Type | File size | Tokens | Run folder |
|---|--:|--:|---|
| `fix_errors` | 35,388 | 8,744 | `HalfCheetah-v5_pod_rep_30gen_run04_20260329_110238` |
| `fix_errors` | 35,549 | 9,693 | `Reacher-v5_prop_20260320_181045` |
| `fix_errors` | 36,281 | 8,881 | `HalfCheetah-v5_pod_rep_30gen_run28_20260405_130849` |
| `fix_errors` | 38,880 | 8,741 | `LunarLander-v3_ab1_20260301_012309` |
| `fix_errors` | 43,418 | 8,489 | `HalfCheetah-v5_prop_30gen_run20_20260209_222157` |
| `fix_errors` | 45,818 | 11,379 | `HalfCheetah-v5_pod_rep_30gen_run07_20260128_201107` |
| `fix_errors` | 46,465 | 11,835 | `HalfCheetah-v5_prop_30gen_run25_20260403_234955` |
| `fix_errors` | 47,580 | 10,976 | `HalfCheetah-v5_prop_30gen_run20_20260209_222157` |
| `fix_errors` | 48,822 | 8,976 | `LunarLander-v3_ab1_20251219_230336` |
| `fix_errors` | 55,109 | 14,315 | `Swimmer-v5_pod_rep_30gen_run19_20260203_213206` |
| `fix_errors` | 111,622 | 16,384 or more | `Swimmer-v5_prop_30gen_run09_20260414_111852` |
| `fix_errors` | 128,669 | 16,384 or more | `LunarLander-v3_ab4_20260304_145116` |
| `fix_errors` | 161,906 | 16,384 or more | `Swimmer-v5_prop_30gen_run18_20260415_083312` |
| `fix_errors` | 247,594 | 16,384 or more | `LunarLander-v3_ab1_20251219_212020` |
| `improve_policy` | 25,287 | 8,242 | `HalfCheetah-v5_prop_30gen_run04_20260124_012819` |
| `improve_policy` | 29,339 | 8,676 | `HalfCheetah-v5_prop_30gen_run15_20260209_003647` |
| `improve_policy` | 29,505 | 8,822 | `HalfCheetah-v5_prop_30gen_run03_20260124_011158` |
| `improve_policy` | 30,379 | 16,384 or more | `Pendulum-v1_pod_rep_30gen_run06_20260126_023056` |
| `improve_policy` | 31,232 | 8,915 | `HalfCheetah-v5_prop_30gen_run19_20260208_090157` |
| `improve_policy` | 31,528 | 8,987 | `HalfCheetah-v5_prop_30gen_run19_20260208_090157` |
| `improve_policy` | 38,746 | 9,578 | `Swimmer-v5_prop_30gen_run01_20260123_131142` |
| `improve_policy` | 98,782 | 16,384 or more | `HalfCheetah-v5_pod_rep_30gen_run08_20260328_221438` |
| `improve_policy` | 164,603 | 16,384 or more | `HalfCheetah-v5_pod_rep_30gen_run06_20260126_082507` |

They belong to 21 runs: HalfCheetah-v5 prop 6, HalfCheetah-v5 pod_rep 5, LunarLander-v3 ab1 3, Swimmer-v5 prop 3, LunarLander-v3 ab4 1, Pendulum-v1 pod_rep 1, Reacher-v5 prop 1, Swimmer-v5 pod_rep 1.

The two configurations compared with MLES:

| Configuration | Code prompts | Files of 24 kB or more | of 28 kB or more | Counted among them (tokens) | Prompts found above the window |
|---|--:|--:|--:|---|--:|
| LunarLander-v3 prop | 20,676 | 0 | 0 | none | 0 |
| Pendulum-v1 prop | 50,766 | 4 | 0 | 5,439, 6,493 | 0 |

Prompt plus saved answer, by the size of the two files together (the saved answer is the cleaned code, so the tokens written by the model are at least these):

| | Calls | 25 kB or more | 28 kB or more | 33 kB or more | 45 kB or more | 100 kB or more | 300 kB or more |
|---|--:|--:|--:|--:|--:|--:|--:|
| all code calls | 653,645 | 31,662 (4.84%) | 14,482 (2.22%) | 1,458 (0.22%) | 505 (0.08%) | 179 (0.03%) | 18 (0.00%) |
| LunarLander-v3 prop | 20,676 | 468 | 92 | 30 | 10 | 5 | 1 |
| Pendulum-v1 prop | 50,766 | 645 | 254 | 86 | 32 | 8 | 1 |

At the median of 3.91 bytes per token, 8,192 tokens are about 32 kB; at the smallest and largest ratios seen, 25 and 45 kB.

Model-server logs of the ECPG campaigns kept on disk: 247, of which 7 hold more than 50 kB. Lines that report a cut prompt: 1 (`time=2026-04-22T07:31:17.256-03:00 level=WARN source=runner.go:186 msg="truncating input prompt" limit=8192 prompt=27579 keep=4 new=8192`).

## 5. Context the server gives when the request sets none

| Model | Context | Unloaded first |
|---|--:|---|
| `qwen3-coder:30b` | 4,096 | yes |
| `qwen3-vl:8b` | 8,192 | yes |

`OLLAMA_*` variables of the job: `OLLAMA_HOST`, `OLLAMA_MODELS`. Shell start-up files read: `/home/raphael/.bashrc` (0 lines that mention Ollama), `/home/raphael/.profile` (0 lines that mention Ollama).

## 6. Published runs older than the context option

History of `ollama_wrapper.py` in the repository of the campaign code (newest first):

- `87b2c134 2025-12-18 19:32:32 -0300 Add InvertedPendulum-v5 env, fix context window (num_ctx 8192), update demo paths`
- `d7871451 2025-12-14 15:19:28 -0300 Fix 4 critical bugs: validator, best_reward_ever, metrics filtering, parent_reward`
- `0ce93c29 2025-12-06 19:31:32 -0300 Ablation study: CLI args, parallel execution, POPULATION_SIZE=18`

First prompt of the 780 published runs, by month: 2025-12 180, 2026-01 70, 2026-02 50, 2026-03 392, 2026-04 88. Runs whose first prompt is earlier than 17 December 2025: 4.

| Run folder | First prompt | Last prompt | Prompt files | Prompts of 12 kB or more | Estimated above 4,096 tokens | Published score |
|---|---|---|--:|--:|--:|--:|
| `LunarLander-v3_BL_20251214_174240` | 2025-12-14 18:11 | 2025-12-14 22:45 | 397 | 0 | 0.0 | -124.39 |
| `LunarLander-v3_ab3_20251214_215017` | 2025-12-14 21:50 | 2025-12-14 22:57 | 683 | 1 | 0.0 | -1.82 |
| `Reacher-v5_ab3_20251215_153430` | 2025-12-15 15:34 | 2025-12-15 17:22 | 644 | 15 | 2.0 | -7.80 |
| `Reacher-v5_BL_20251216_171130` | 2025-12-16 17:11 | 2025-12-16 17:31 | 360 | 0 | 0.0 | -109.28 |

The estimate takes, for each size class of 2 kB from 12 kB up, the share of the token sample that is above 4,096 tokens; prompts under 12 kB are below it (at the smallest ratio seen, 12 kB are 3,957 tokens).

Calls of the four cells by the size of prompt plus saved answer (4,096 tokens are about 16 kB at the median ratio):

| Cell (30 runs) | Code calls | Largest prompt plus answer | 13 kB or more | 16 kB or more | 22 kB or more |
|---|--:|--:|--:|--:|--:|
| LunarLander-v3 BL | 10,856 | 12,775 bytes | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| LunarLander-v3 ab3 | 20,516 | 442,481 bytes | 4,836 (23.6%) | 2,596 (12.7%) | 524 (2.6%) |
| Reacher-v5 BL | 10,816 | 12,580 bytes | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Reacher-v5 ab3 | 17,754 | 296,710 bytes | 9,241 (52.1%) | 5,611 (31.6%) | 1,057 (6.0%) |

The contrasts of the ablation that use these cells, with the 30 published runs and without the early run (positive d: the feature helps):

| Environment | Contrast | d, 30 runs | p | d, without the early run | p |
|---|---|--:|--:|--:|--:|
| LunarLander-v3 | video analysis: prop against ab3 | +0.991 | 0.0025 | +1.002 | 0.0019 |
| LunarLander-v3 | refinement: BL2 against BL | +1.333 | 4.8e-07 | +1.345 | 5.4e-07 |
| Reacher-v5 | video analysis: prop against ab3 | +0.092 | 0.85 | +0.091 | 0.91 |
| Reacher-v5 | refinement: BL2 against BL | +3.270 | 1.2e-10 | +3.235 | 1.7e-10 |

