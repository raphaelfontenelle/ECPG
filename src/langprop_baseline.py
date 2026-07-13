"""
LangProp Baseline for ECPG Thesis
==================================
Faithful re-implementation of LangProp (Ishida et al., 2024, ICLR Workshop)
adapted to the RL control setting, for direct experimental comparison against ECPG.

LangProp treats LLM code generation as a training loop:
  - Maintains a RANKED POLICY BANK (priority queue of code candidates)
  - Refines a SINGLE LINEAGE sequentially using execution feedback
  - Selects the best policy by performance (validation-style selection)
  - Uses NO visual/VLM feedback (this is a key distinction from ECPG)

DESIGN DECISIONS (for thesis fairness):
  - Same evaluation protocol as ECPG: median of 21 deterministic episodes
    (reuses the tested PolicyExecutor, so the only variable under study is the
     search/refinement STRATEGY, not the evaluation).
  - Same LLM as ECPG: Qwen3-Coder 30B via Ollama.
  - Output written in the SAME experiment_state.json format as ECPG, so the
    existing extraction and statistics pipeline (extract_all_data_30runs.py,
    mann_whitney_pvalues.py) works unchanged.

WHAT MAKES THIS LANGPROP AND NOT ECPG:
  1. Single-lineage sequential refinement (NO population, NO elitism, NO mutation operators)
  2. NO visual feedback from a VLM (video analysis disabled)
  3. Priority-ranked policy bank; refinement always proceeds from the current best

Reuses ECPG modules: config, env_scraper, llm_manager (or llm_factory), executor.

Usage:
  python3 src/langprop_baseline.py --env Swimmer-v5 --run 1 --steps 200 --initial 10 --bank 10

Run on a compute node (MuJoCo needs it):
  sbatch --wrap="cd <repo-root> && python3 src/langprop_baseline.py --env Swimmer-v5 --run 1" \
         --nodelist=<cluster-node> --gres=gpu:1 --time=24:00:00
"""

import os
import sys
import json
import time
import argparse
import numpy as np

# Reuse ECPG infrastructure
import config
from env_scraper import EnvironmentScraper
from executor import PolicyExecutor


def get_llm():
    """
    Instantiate the same LLM used by ECPG (Qwen3-Coder 30B via Ollama).
    Tries the project's factory first, falls back to a direct LLMManager.
    """
    try:
        from llm_factory import create_llm_manager
        return create_llm_manager()
    except Exception:
        from llm_manager import LLMManager
        # Code-generation model from config (hybrid system)
        provider = getattr(config, "CODE_GENERATION_LLM_PROVIDER", "ollama")
        model = getattr(config, "CODE_GENERATION_LLM_MODEL", "qwen3-coder:30b")
        return LLMManager(provider, model)


# ----------------------------------------------------------------------------
# LangProp-specific configuration
# ----------------------------------------------------------------------------
# CRITICAL: LangProp does NOT use visual feedback. We force these OFF so the
# refinement signal is purely performance-based (reward + episode rewards),
# which is exactly what distinguishes LangProp from ECPG.
config.USE_DEMO_VIDEO = False
config.SHOW_DETAILED_METRICS = False
# Disable video analysis everywhere it might be consulted.
if hasattr(config, "USE_VIDEO_ANALYSIS"):
    config.USE_VIDEO_ANALYSIS = False


class PolicyCandidate:
    """A single code policy with its evaluation score."""
    __slots__ = ["code", "score", "episode_rewards", "best_episode", "origin"]

    def __init__(self, code, score, episode_rewards, best_episode, origin):
        self.code = code
        self.score = score                  # median of 21 episodes
        self.episode_rewards = episode_rewards
        self.best_episode = best_episode
        self.origin = origin                # provenance string for logging


class LangPropBaseline:
    """
    LangProp training loop adapted to RL control.

    Algorithm:
      1. Generate `n_initial` candidate policies with the LLM.
      2. Evaluate each (median of 21 episodes). Build a ranked policy bank.
      3. For `n_steps` update steps:
           a. Take the best candidate in the bank (priority selection).
           b. Build performance feedback (reward + episode rewards; NO video).
           c. LLM rewrites the code (improve_policy, video_path=None).
           d. Evaluate the rewrite (median of 21 episodes).
           e. Insert into the bank; keep the top `bank_size`.
           f. Track best_reward_ever / best_policy_ever.
      4. Save results in ECPG-compatible experiment_state.json format.
    """

    def __init__(self, env_name, run_num, n_initial, n_steps, bank_size, output_dir):
        self.env_name = env_name
        self.run_num = run_num
        self.n_initial = n_initial
        self.n_steps = n_steps
        self.bank_size = bank_size
        self.output_dir = output_dir

        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "checkpoints"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "policies"), exist_ok=True)

        self.scraper = EnvironmentScraper()
        self.env_info = self.scraper.get_environment_info(env_name)
        self.llm = get_llm()
        self.executor = PolicyExecutor(env_name)

        self.bank = []                 # list[PolicyCandidate], kept sorted desc by score
        self.best_reward_ever = -float("inf")
        self.best_policy_ever = ""
        self.best_policy_info = {}
        self.history = []              # per-step log for experiment_state.json

    # ---- evaluation -------------------------------------------------------
    def _evaluate(self, code, tag):
        """Evaluate a policy with the SAME protocol as ECPG (median of 21 eps)."""
        success, results, error = self.executor.execute_policy(
            policy_code=code, record_video=False, video_name=None,
            max_retries=3, generation_number=0
        )
        if not success or results is None:
            return None, None, None, error
        score = results.get("avg", -float("inf"))            # 'avg' is the MEDIAN
        episode_rewards = results.get("episode_rewards", [])
        best_episode = results.get("best", -float("inf"))
        # sanitize non-finite
        if score is None or not np.isfinite(score):
            return None, None, None, "non-finite score"
        return score, episode_rewards, best_episode, None

    # ---- bank management --------------------------------------------------
    def _insert(self, candidate):
        self.bank.append(candidate)
        self.bank.sort(key=lambda c: c.score, reverse=True)
        self.bank = self.bank[: self.bank_size]

    def _update_global_best(self, candidate, step_label):
        if candidate.score > self.best_reward_ever:
            self.best_reward_ever = candidate.score
            self.best_policy_ever = candidate.code
            self.best_policy_info = {
                "step": step_label,
                "score": candidate.score,
                "best_episode": candidate.best_episode,
                "origin": candidate.origin,
            }
            # Persist the new best policy file
            fname = os.path.join(self.output_dir, "policies",
                                 f"best_step_{step_label}_policy.py")
            with open(fname, "w") as f:
                f.write(candidate.code)

    # ---- feedback (LangProp: performance only, NO video) ------------------
    def _build_feedback(self, candidate):
        """
        LangProp feedback = execution performance only.
        Explicitly NO 'visual_feedback' and NO 'metrics' keys, so improve_policy
        refines from the reward signal alone (the defining LangProp behaviour).
        """
        return {
            "avg": candidate.score,
            "best": candidate.best_episode,
            "best_historical": candidate.score,
            "best_reward_ever": self.best_reward_ever,
            "episode_rewards": candidate.episode_rewards,
            # NOTE: no 'visual_feedback', no 'metrics' -> pure performance signal
        }

    # ---- checkpointing in ECPG-compatible format --------------------------
    def _save_checkpoint(self, step):
        """
        Write experiment_state.json compatible with extract_all_data_30runs.py.
        We emulate the ECPG schema: best_reward_ever + best_policy_ever +
        all_generations (here, each 'generation' is one update step holding the
        current bank, so per-step max/median can still be recovered if needed).
        """
        all_generations = []
        for entry in self.history:
            # each step recorded as a 1-item "generation" list with the new candidate
            all_generations.append([
                {"reward": entry["score"], "pop_num": 0, "step": entry["step"]}
            ])

        state = {
            "method": "LangProp",
            "environment": self.env_name,
            "run": self.run_num,
            "generation": step,                  # for compatibility (last step index)
            "population_idx": 0,
            "iteration": 0,
            "all_generations": all_generations,
            "best_reward_ever": self.best_reward_ever,
            "best_policy_ever": self.best_policy_ever,
            "best_policy_info": self.best_policy_info,
            "langprop_config": {
                "n_initial": self.n_initial,
                "n_steps": self.n_steps,
                "bank_size": self.bank_size,
                "uses_visual_feedback": False,
                "search_strategy": "single-lineage sequential refinement",
            },
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        path = os.path.join(self.output_dir, "checkpoints", "experiment_state.json")
        with open(path, "w") as f:
            json.dump(state, f, indent=2)

    # ---- main loop --------------------------------------------------------
    def run(self):
        print("=" * 70)
        print(f"LangProp baseline | {self.env_name} | run {self.run_num:02d}")
        print(f"  initial={self.n_initial}  steps={self.n_steps}  bank={self.bank_size}")
        print(f"  visual_feedback=DISABLED (LangProp)  eval=median of 21 episodes")
        print("=" * 70)

        # --- Phase 1: seed the bank with initial policies ---
        for i in range(self.n_initial):
            code = self.llm.generate_initial_policy(self.env_info, gen_num=0, pop_num=i)
            score, eps, best_ep, err = self._evaluate(code, f"init_{i}")
            if score is None:
                print(f"  [init {i}] invalid ({err}); skipping")
                continue
            cand = PolicyCandidate(code, score, eps, best_ep, f"init_{i}")
            self._insert(cand)
            self._update_global_best(cand, f"init_{i}")
            self.history.append({"step": f"init_{i}", "score": score})
            print(f"  [init {i}] score={score:.2f}  best_ever={self.best_reward_ever:.2f}")

        if not self.bank:
            print("  ERROR: no valid initial policy. Aborting.")
            return

        # --- Phase 2: sequential refinement (the LangProp training loop) ---
        for step in range(self.n_steps):
            parent = self.bank[0]                 # priority selection: current best
            feedback = self._build_feedback(parent)
            try:
                new_code = self.llm.improve_policy(
                    current_code=parent.code,
                    feedback=feedback,
                    env_info=self.env_info,
                    video_path=None,              # CRITICAL: LangProp has no video
                    gen_num=step, pop_num=0, iteration=0,
                )
            except Exception as e:
                print(f"  [step {step}] improve_policy failed: {e}")
                continue

            score, eps, best_ep, err = self._evaluate(new_code, f"step_{step}")
            if score is None:
                print(f"  [step {step}] invalid rewrite ({err}); keeping bank")
                self.history.append({"step": f"step_{step}", "score": parent.score})
                continue

            prev_best = self.best_reward_ever
            cand = PolicyCandidate(new_code, score, eps, best_ep,
                                   origin=f"refine_from_{parent.origin}")
            self._insert(cand)
            self._update_global_best(cand, f"step_{step}")
            self.history.append({"step": f"step_{step}", "score": score})

            flag = "  <== new best" if score > prev_best else ""
            print(f"  [step {step:3d}] score={score:8.2f}  "
                  f"bank_top={self.bank[0].score:8.2f}  "
                  f"best_ever={self.best_reward_ever:8.2f}{flag}")

            # checkpoint every 10 steps and at the end
            if step % 10 == 0 or step == self.n_steps - 1:
                self._save_checkpoint(step)

        self._save_checkpoint(self.n_steps - 1)
        print("=" * 70)
        print(f"DONE | best_reward_ever = {self.best_reward_ever:.2f}")
        print(f"  saved: {self.output_dir}")
        print("=" * 70)


def main():
    ap = argparse.ArgumentParser(description="LangProp baseline for ECPG thesis")
    ap.add_argument("--env", required=True,
                    help="Environment (e.g., Swimmer-v5, Pendulum-v1, HalfCheetah-v5)")
    ap.add_argument("--run", type=int, default=1, help="Run number (for 30-run studies)")
    ap.add_argument("--initial", type=int, default=10,
                    help="Number of initial seed policies")
    ap.add_argument("--steps", type=int, default=200,
                    help="Number of sequential refinement steps (compute budget)")
    ap.add_argument("--bank", type=int, default=10, help="Policy bank size (top-k kept)")
    ap.add_argument("--outdir", default=None, help="Output directory")
    args = ap.parse_args()

    outdir = args.outdir or os.path.join(
        "langprop_outputs", f"{args.env}_langprop_run{args.run:02d}_"
        + time.strftime("%Y%m%d_%H%M%S")
    )

    lp = LangPropBaseline(
        env_name=args.env, run_num=args.run,
        n_initial=args.initial, n_steps=args.steps,
        bank_size=args.bank, output_dir=outdir,
    )
    lp.run()


if __name__ == "__main__":
    main()
