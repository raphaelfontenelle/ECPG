#!/usr/bin/env python3
"""
ECPG Ablation Study Pipeline
==============================

Systematic ablation study to measure individual feature contributions.

EXPERIMENT STRUCTURE (from advisor's whiteboard):
- BL: Baseline - all features disabled, MAX_ITERATIONS=0
- prop: Progressive - core features (elitism + aggr_mut + video_analysis)
- ab1: prop without elitism (measures elitism contribution)
- ab2: prop without aggr_mut (measures aggr_mut contribution)
- ab3: prop without video_analysis (measures video contribution)
- ab4: prop without MAX_ITERATIONS (measures iteration refinement contribution)
- pod_rep: Reproducibility test - prop + demo_video
- metrics: prop + task_specific_metrics
- full: All features enabled

IMPORTANT: This script uses command line arguments to configure main.py,
allowing parallel execution on multiple servers without config.py conflicts.

RECOVERY SUPPORT: If an experiment is incomplete (gen < 19), the script will
automatically resume from the existing checkpoint using --resume flag.

Usage:
    python run_ablation_study.py                    # Run all experiments
    python run_ablation_study.py --env Reacher-v5   # Single environment
    python run_ablation_study.py --dry-run          # Show plan without running
    python run_ablation_study.py --part 1           # Run only part 1
    python run_ablation_study.py --config prop      # Run single config
    python run_ablation_study.py --configs prop,ab1,ab2  # Run multiple configs
"""

import argparse
import os
import sys
import json
import time
import shutil
import subprocess
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from pathlib import Path


# =============================================================================
# ABLATION STUDY CONFIGURATION
# =============================================================================

# Base configuration applied to ALL experiments
BASE_CONFIG = {
    "NUM_GENERATIONS": 20,
    "POPULATION_SIZE": 18,
    "EPISODES_PER_EVAL": 21,  # Median-based evaluation (21 episodes, use 11th)
    "USE_PARALLEL": True,
    "MAX_WORKERS": 4,
    
    # Video configuration
    "VIDEO_ANALYSIS_BY_LLM": True,
    "VIDEO_ANALYSIS_EVERY_N": 1,
    "VIDEO_ANALYSIS_MODE": "median",  # Record median episode
    
    # LLM configuration (hybrid system)
    "USE_HYBRID_LLM_SYSTEM": True,
    "VIDEO_ANALYSIS_LLM_PROVIDER": "ollama",
    "VIDEO_ANALYSIS_LLM_MODEL": "qwen3-vl:8b",
    "CODE_GENERATION_LLM_PROVIDER": "ollama",
    "CODE_GENERATION_LLM_MODEL": "qwen3-coder:30b",
    
    # Other settings
    "PURE_METRICS_ONLY": True,
    "MAX_ERROR_FIX_RETRIES": 5,
    "NO_PROGRESS_THRESHOLD": 3,
}

# =============================================================================
# ABLATION CONFIGURATIONS (from advisor's whiteboard)
# =============================================================================
# 
# | Feature              | BL | prop | ab1 | ab2 | ab3 | ab4 | pod_rep | metrics | full |
# |----------------------|----|------|-----|-----|-----|-----|---------|---------|------|
# | Demo Video           | 0  | 0    | 0   | 0   | 0   | 0   | 1       | 0       | 1    |
# | Elitism              | 0  | 1    | 0   | 1   | 1   | 1   | 1       | 1       | 1    |
# | Aggr. Mut.           | 0  | 1    | 1   | 0   | 1   | 1   | 1       | 1       | 1    |
# | Task-specific Metrics| 0  | 0    | 0   | 0   | 0   | 0   | 0       | 1       | 1    |
# | Video Analysis       | 0  | 1    | 1   | 1   | 0   | 1   | 1       | 1       | 1    |
# | MAX_ITERATIONS       | 0  | 2    | 2   | 2   | 2   | 0   | 2       | 2       | 2    |
# =============================================================================
#
# RETEST DISTRIBUTION (after num_ctx fix):
# - BL and ab3 don't use Video Analysis, so they DON'T need retest
# - All others (prop, ab1, ab2, ab4, pod_rep, metrics, full) need retest
#
# Server distribution for retest:
# - <cluster-node> (2 GPUs): prop, ab1, ab2, pod_rep (LunarLander) + prop, ab1 (Reacher)
# - <cluster-node> (1 GPU): ab4, metrics (LunarLander) + ab2, ab4 (Reacher)
# - <cluster-node> (1 GPU): full (LunarLander) + pod_rep, metrics, full (Reacher)
# =============================================================================

ABLATION_CONFIGS = {
    "BL": {
        "name": "Baseline",
        "description": "All features disabled - minimum functional system",
        "config": {
            "USE_DEMO_VIDEO": False,
            "ELITISM_ENABLED": False,
            "ELITISM_COUNT": 2,
            "AGGRESSIVE_MUTATION_ENABLED": False,
            "AGGRESSIVE_MUTATION_COUNT": 0,
            "SHOW_DETAILED_METRICS": False,
            "VIDEO_ANALYSIS_BY_LLM": False,
            "MAX_ITERATIONS_PER_POPULATION": 0,
            "NUM_GENERATIONS": 20,
        },
        "part": 9999,  # No retest needed (no video analysis)
        "needs_retest": False,
    },
    "BL2": {
        "name": "Baseline with Iterations",
        "description": "All features disabled except MAX_ITERATIONS=2",
        "config": {
            "USE_DEMO_VIDEO": False,
            "ELITISM_ENABLED": False,
            "ELITISM_COUNT": 2,
            "AGGRESSIVE_MUTATION_ENABLED": False,
            "AGGRESSIVE_MUTATION_COUNT": 0,
            "SHOW_DETAILED_METRICS": False,
            "VIDEO_ANALYSIS_BY_LLM": False,
            "MAX_ITERATIONS_PER_POPULATION": 2,
            "NUM_GENERATIONS": 20,
        },
        "part": 0,  # No video analysis
        "needs_retest": False,
    },
    "prop": {
        "name": "Progressive",
        "description": "Core features: elitism + aggressive mutation + video analysis",
        "config": {
            "USE_DEMO_VIDEO": False,
            "ELITISM_ENABLED": True,
            "ELITISM_COUNT": 2,
            "AGGRESSIVE_MUTATION_ENABLED": True,
            "AGGRESSIVE_MUTATION_COUNT": 2,
            "SHOW_DETAILED_METRICS": False,
            "VIDEO_ANALYSIS_BY_LLM": True,
            "MAX_ITERATIONS_PER_POPULATION": 2,
        },
        "part": 1,  # <cluster-node>
        "needs_retest": True,
    },
    "ab1": {
        "name": "Ablation 1 (no elitism)",
        "description": "prop without elitism - measures elitism contribution",
        "config": {
            "USE_DEMO_VIDEO": False,
            "ELITISM_ENABLED": False,
            "ELITISM_COUNT": 2,
            "AGGRESSIVE_MUTATION_ENABLED": True,
            "AGGRESSIVE_MUTATION_COUNT": 2,
            "SHOW_DETAILED_METRICS": False,
            "VIDEO_ANALYSIS_BY_LLM": True,
            "MAX_ITERATIONS_PER_POPULATION": 2,
            "NUM_GENERATIONS": 20,
        },
        "part": 1,  # <cluster-node>
        "needs_retest": True,
    },
    "ab2": {
        "name": "Ablation 2 (no aggr_mut)",
        "description": "prop without aggressive mutation - measures aggr_mut contribution",
        "config": {
            "USE_DEMO_VIDEO": False,
            "ELITISM_ENABLED": True,
            "ELITISM_COUNT": 2,
            "AGGRESSIVE_MUTATION_ENABLED": False,
            "AGGRESSIVE_MUTATION_COUNT": 0,
            "SHOW_DETAILED_METRICS": False,
            "VIDEO_ANALYSIS_BY_LLM": True,
            "MAX_ITERATIONS_PER_POPULATION": 2,
        },
        "part": 1,  # <cluster-node> for Lunar, <cluster-node> for Reacher
        "needs_retest": True,
    },
    "ab3": {
        "name": "Ablation 3 (no video)",
        "description": "prop without video analysis - measures video contribution",
        "config": {
            "USE_DEMO_VIDEO": False,
            "ELITISM_ENABLED": True,
            "ELITISM_COUNT": 2,
            "AGGRESSIVE_MUTATION_ENABLED": True,
            "AGGRESSIVE_MUTATION_COUNT": 2,
            "SHOW_DETAILED_METRICS": False,
            "VIDEO_ANALYSIS_BY_LLM": False,
            "MAX_ITERATIONS_PER_POPULATION": 2,
        },
        "part": 9999,  # No retest needed (no video analysis)
        "needs_retest": False,
    },
    "ab4": {
        "name": "Ablation 4 (no iterations)",
        "description": "prop without MAX_ITERATIONS - measures iteration refinement contribution",
        "config": {
            "USE_DEMO_VIDEO": False,
            "ELITISM_ENABLED": True,
            "ELITISM_COUNT": 2,
            "AGGRESSIVE_MUTATION_ENABLED": True,
            "AGGRESSIVE_MUTATION_COUNT": 2,
            "SHOW_DETAILED_METRICS": False,
            "VIDEO_ANALYSIS_BY_LLM": True,
            "MAX_ITERATIONS_PER_POPULATION": 0,
        },
        "part": 2,  # <cluster-node>
        "needs_retest": True,
    },
    "pod_rep": {
        "name": "Reproducibility (with demo)",
        "description": "prop + demo video - tests reference video feature",
        "config": {
            "USE_DEMO_VIDEO": True,
            "ELITISM_ENABLED": True,
            "ELITISM_COUNT": 2,
            "AGGRESSIVE_MUTATION_ENABLED": True,
            "AGGRESSIVE_MUTATION_COUNT": 2,
            "SHOW_DETAILED_METRICS": False,
            "VIDEO_ANALYSIS_BY_LLM": True,
            "MAX_ITERATIONS_PER_POPULATION": 2,
        },
        "part": 1,  # <cluster-node> for Lunar, <cluster-node> for Reacher
        "needs_retest": True,
    },
    "metrics": {
        "name": "Task-specific Metrics",
        "description": "prop + detailed metrics - tests metric feedback contribution",
        "config": {
            "USE_DEMO_VIDEO": False,
            "ELITISM_ENABLED": True,
            "ELITISM_COUNT": 2,
            "AGGRESSIVE_MUTATION_ENABLED": True,
            "AGGRESSIVE_MUTATION_COUNT": 2,
            "SHOW_DETAILED_METRICS": True,
            "VIDEO_ANALYSIS_BY_LLM": True,
            "MAX_ITERATIONS_PER_POPULATION": 2,
        },
        "part": 2,  # <cluster-node> for Lunar, <cluster-node> for Reacher
        "needs_retest": True,
    },
    "full": {
        "name": "Full System",
        "description": "All features enabled - maximum configuration",
        "config": {
            "USE_DEMO_VIDEO": True,
            "ELITISM_ENABLED": True,
            "ELITISM_COUNT": 2,
            "AGGRESSIVE_MUTATION_ENABLED": True,
            "AGGRESSIVE_MUTATION_COUNT": 2,
            "SHOW_DETAILED_METRICS": True,
            "VIDEO_ANALYSIS_BY_LLM": True,
            "MAX_ITERATIONS_PER_POPULATION": 2,
        },
        "part": 3,  # <cluster-node>
        "needs_retest": True,
    },
}

# Environments to test
ENVIRONMENTS = {
    "LunarLander-v3": {
        "type": "discrete",
        "difficulty": "medium",
        "success_threshold": 200.0,
        "excellent_threshold": 250.0,
        "ppo_baseline": 211.63,
        "ppo_std": 76.19,
        "menu_option": 13,
    },
    "Reacher-v5": {
        "type": "continuous",
        "difficulty": "easy-medium",
        "success_threshold": -5.0,
        "excellent_threshold": -3.5,
        "ppo_baseline": -4.81,
        "ppo_std": 2.47,
        "menu_option": 7,
    },
}


# =============================================================================
# ABLATION STUDY CLASS
# =============================================================================

class AblationStudy:
    """
    Manager for ECPG ablation study experiments
    """
    
    def __init__(self, output_dir: str = "ablation_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.output_dir / f"ablation_{self.timestamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        self.results_file = self.run_dir / "results.json"
        self.log_file = self.run_dir / "ablation.log"
        
        self.results = {
            "metadata": {
                "timestamp": self.timestamp,
                "base_config": BASE_CONFIG,
                "ablation_configs": {k: v["config"] for k, v in ABLATION_CONFIGS.items()},
            },
            "experiments": [],
        }
    
    def log(self, message: str, also_print: bool = True):
        """Log message to file and console"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_msg = f"[{timestamp}] {message}"
        
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(log_msg + "\n")
        
        if also_print:
            print(log_msg)
    
    def create_experiment_list(
        self, 
        environments: List[str], 
        part: Optional[int] = None,
        config_filter: Optional[List[str]] = None,
        retest_only: bool = False,
    ) -> List[Dict]:
        """
        Create list of experiments to run
        
        Args:
            environments: List of environment names
            part: If specified, only include experiments from this part
            config_filter: If specified, only include these specific configs
            retest_only: If True, only include configs that need retest (have video analysis)
        
        Returns:
            List of experiment configurations
        """
        experiments = []
        
        for env_name in environments:
            env_info = ENVIRONMENTS[env_name]
            
            for config_id, config_info in ABLATION_CONFIGS.items():
                # Filter by specific configs if provided
                if config_filter is not None and config_id not in config_filter:
                    continue
                
                # Filter by part if specified
                if part is not None and config_info["part"] != part:
                    continue
                
                # Filter by retest need
                if retest_only and not config_info.get("needs_retest", False):
                    continue
                
                # Merge base config with ablation-specific config
                full_config = {**BASE_CONFIG, **config_info["config"]}
                
                experiments.append({
                    "id": f"{env_name}_{config_id}",
                    "environment": env_name,
                    "ablation_id": config_id,
                    "ablation_name": config_info["name"],
                    "description": config_info["description"],
                    "config": full_config,
                    "part": config_info["part"],
                    "needs_retest": config_info.get("needs_retest", False),
                    "status": "pending",
                })
        
        return experiments
    
    def print_experiment_plan(self, experiments: List[Dict]):
        """Display experiment plan"""
        print("\n" + "="*80)
        print("ECPG ABLATION STUDY - EXPERIMENT PLAN")
        print("="*80)
        
        # Group by environment
        envs = {}
        for exp in experiments:
            env = exp["environment"]
            if env not in envs:
                envs[env] = []
            envs[env].append(exp)
        
        for env_name, env_experiments in envs.items():
            env_info = ENVIRONMENTS[env_name]
            print(f"\n{'='*80}")
            print(f"ENVIRONMENT: {env_name}")
            print(f"  Type: {env_info['type']}")
            print(f"  PPO Baseline: {env_info['ppo_baseline']}")
            print(f"  Success threshold: {env_info['success_threshold']}")
            print(f"{'='*80}")
            
            print(f"\n{'ID':<30} {'Name':<30} {'Retest':<8}")
            print("-"*70)
            
            for exp in env_experiments:
                retest = "YES" if exp.get("needs_retest", False) else "no"
                print(f"{exp['ablation_id']:<30} {exp['ablation_name']:<30} {retest:<8}")
        
        print(f"\n{'='*80}")
        print(f"TOTAL: {len(experiments)} experiments")
        print(f"{'='*80}")
        
        # Print feature matrix
        self._print_feature_matrix()
    
    def _print_feature_matrix(self):
        """Print the feature configuration matrix"""
        print("\nFEATURE CONFIGURATION MATRIX:")
        print("-"*80)
        
        features = [
            ("Demo Video", "USE_DEMO_VIDEO"),
            ("Elitism", "ELITISM_ENABLED"),
            ("Aggr. Mutation", "AGGRESSIVE_MUTATION_ENABLED"),
            ("Task Metrics", "SHOW_DETAILED_METRICS"),
            ("Video Analysis", "VIDEO_ANALYSIS_BY_LLM"),
            ("MAX_ITERATIONS", "MAX_ITERATIONS_PER_POPULATION"),
        ]
        
        # Header
        header = f"{'Feature':<20}"
        for config_id in ABLATION_CONFIGS.keys():
            header += f"{config_id:>8}"
        print(header)
        print("-"*80)
        
        # Rows
        for feature_name, config_key in features:
            row = f"{feature_name:<20}"
            for config_id, config_info in ABLATION_CONFIGS.items():
                value = config_info["config"].get(config_key, "?")
                if isinstance(value, bool):
                    value = "1" if value else "0"
                row += f"{str(value):>8}"
            print(row)
        
        print("-"*80)
    
    def _build_command_args(self, experiment: Dict, resume_from: Optional[str] = None) -> Tuple[List[str], str]:
        """
        Build command line arguments for main.py based on experiment config
        """
        config = experiment["config"]
        env_name = experiment["environment"]
        
        # Use existing directory for resume, or create new one
        if resume_from:
            run_id = resume_from
        else:
            run_id = f"{env_name}_{experiment['ablation_id']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        args = [
            sys.executable, str(Path(__file__).resolve().parent.parent / "src" / "main.py"),
            "--env", env_name,
            "--ollama",
            "--run-dir", f"outputs/{run_id}",
        ]
        
        if resume_from:
            args.append("--resume")
        
        # Evolution parameters
        if "NUM_GENERATIONS" in config:
            args.extend(["--generations", str(config["NUM_GENERATIONS"])])
        
        if "POPULATION_SIZE" in config:
            args.extend(["--population", str(config["POPULATION_SIZE"])])
        
        # Video mode
        if "VIDEO_ANALYSIS_MODE" in config:
            args.extend(["--video-mode", config["VIDEO_ANALYSIS_MODE"]])
        
        # Elitism
        if config.get("ELITISM_ENABLED", False):
            args.append("--elitism")
            if "ELITISM_COUNT" in config:
                args.extend(["--elitism-count", str(config["ELITISM_COUNT"])])
        else:
            args.append("--no-elitism")
        
        # Aggressive Mutation
        if config.get("AGGRESSIVE_MUTATION_ENABLED", False):
            args.append("--aggressive-mutation")
            if "AGGRESSIVE_MUTATION_COUNT" in config:
                args.extend(["--aggressive-mutation-count", str(config["AGGRESSIVE_MUTATION_COUNT"])])
        else:
            args.append("--no-aggressive-mutation")
        
        # Video Analysis
        if config.get("VIDEO_ANALYSIS_BY_LLM", False):
            args.append("--video-analysis")
        else:
            args.append("--no-video-analysis")
        
        # Max Iterations
        if "MAX_ITERATIONS_PER_POPULATION" in config:
            args.extend(["--max-iterations", str(config["MAX_ITERATIONS_PER_POPULATION"])])
        
        # Detailed Metrics
        if config.get("SHOW_DETAILED_METRICS", False):
            args.append("--detailed-metrics")
        else:
            args.append("--no-detailed-metrics")
        
        # Demo Video
        if config.get("USE_DEMO_VIDEO", False):
            args.append("--demo-video")
        else:
            args.append("--no-demo-video")
        
        return args, run_id
    
    def run_single_experiment(self, experiment: Dict) -> Dict:
        """
        Run a single ablation experiment
        """
        exp_id = experiment["id"]
        env_name = experiment["environment"]
        env_info = ENVIRONMENTS[env_name]
        
        resume_from = experiment.get("resume_from", None)
        
        self.log(f"\n{'='*60}")
        if resume_from:
            self.log(f"RESUMING: {exp_id}")
            self.log(f"  From directory: {resume_from}")
        else:
            self.log(f"STARTING: {exp_id}")
        self.log(f"  Ablation: {experiment['ablation_name']}")
        self.log(f"  Description: {experiment['description']}")
        self.log(f"{'='*60}")
        
        # Create experiment directory
        exp_dir = self.run_dir / exp_id
        exp_dir.mkdir(parents=True, exist_ok=True)
        
        # Save experiment config
        config_file = exp_dir / "config.json"
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(experiment, f, indent=2)
        
        start_time = time.time()
        
        try:
            cmd_args, run_id = self._build_command_args(experiment, resume_from=resume_from)
            experiment["run_id"] = run_id
            self.log(f"  Run ID: {run_id}")
            self.log(f"  Command: {' '.join(cmd_args[:12])}...")
            
            if resume_from:
                self.log(f"  Resuming main.py from checkpoint for {env_name}...")
            else:
                self.log(f"  Running main.py for {env_name}...")
            
            success = self._run_main_with_args(cmd_args, exp_dir)
            
            elapsed = time.time() - start_time
            
            if success:
                experiment["status"] = "completed"
                if resume_from:
                    self.log(f"  RESUMED & COMPLETED in {elapsed/3600:.2f} hours")
                else:
                    self.log(f"  COMPLETED in {elapsed/3600:.2f} hours")
            else:
                experiment["status"] = "failed"
                self.log(f"  FAILED after {elapsed/3600:.2f} hours")
            
            metrics = self._extract_metrics(exp_dir, env_name, run_id)
            experiment["metrics"] = metrics
            experiment["elapsed_time_hours"] = elapsed / 3600
            
        except Exception as e:
            elapsed = time.time() - start_time
            experiment["status"] = "error"
            experiment["error"] = str(e)
            experiment["elapsed_time_hours"] = elapsed / 3600
            self.log(f"  ERROR: {e}")
        
        return experiment
    
    def _run_main_with_args(self, cmd_args: List[str], exp_dir: Path) -> bool:
        """
        Run main.py with command line arguments
        """
        process = subprocess.Popen(
            cmd_args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(Path(__file__).resolve().parent.parent),
        )
        
        stdout, _ = process.communicate(timeout=86400)  # 24h timeout
        
        output_file = exp_dir / "main_output.log"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(stdout)
        
        if process.returncode != 0:
            raise RuntimeError(f"main.py returned code {process.returncode}")
        
        return True
    
    def _extract_metrics(self, exp_dir: Path, env_name: str, run_id: str = None) -> Dict:
        """
        Extract metrics from ECPG output directory
        """
        metrics = {}
        
        outputs_dir = Path("outputs")
        
        if not outputs_dir.exists():
            return metrics
        
        if run_id:
            target_dir = outputs_dir / run_id
            if not target_dir.exists():
                self.log(f"  WARNING: Run directory not found: {target_dir}")
                return metrics
        else:
            env_dirs = sorted(
                [d for d in outputs_dir.iterdir() if d.is_dir() and env_name in d.name],
                key=lambda x: x.stat().st_mtime,
                reverse=True
            )
            
            if not env_dirs:
                return metrics
            
            target_dir = env_dirs[0]
        
        result_copy = exp_dir / "ecpg_output"
        if target_dir.exists():
            shutil.copytree(target_dir, result_copy, dirs_exist_ok=True)
        
        for json_file in result_copy.rglob("*.json"):
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                
                if "best_reward" in data:
                    metrics["best_reward"] = data["best_reward"]
                if "final_reward" in data:
                    metrics["final_reward"] = data["final_reward"]
                if "generations" in data:
                    metrics["generations"] = data["generations"]
                if "median_reward" in data:
                    metrics["median_reward"] = data["median_reward"]
                    
            except Exception:
                continue
        
        return metrics
    
    def _find_existing_experiment(self, env_name: str, ablation_id: str) -> Optional[Path]:
        """
        Find existing experiment directory for given environment and ablation config.
        """
        outputs_dir = Path("outputs")
        if not outputs_dir.exists():
            return None
        
        pattern = f"{env_name}_{ablation_id}_"
        
        matching_dirs = []
        for d in outputs_dir.iterdir():
            if d.is_dir() and d.name.startswith(pattern):
                matching_dirs.append(d)
        
        if not matching_dirs:
            return None
        
        matching_dirs.sort(key=lambda x: x.name, reverse=True)
        return matching_dirs[0]
    
    def _get_checkpoint_generation(self, output_dir: Path) -> int:
        """
        Get current generation from experiment checkpoint.
        """
        checkpoint_file = output_dir / "checkpoints" / "experiment_state.json"
        
        if not checkpoint_file.exists():
            return -1
        
        try:
            with open(checkpoint_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data.get("generation", -1)
        except Exception:
            return -1
    
    def run_ablation_study(
        self,
        environments: List[str],
        part: Optional[int] = None,
        dry_run: bool = False,
        config_filter: Optional[List[str]] = None,
        retest_only: bool = False,
        force_new: bool = False,
    ):
        """
        Run complete ablation study
        
        Args:
            environments: List of environment names
            part: If specified, only run experiments from this part
            dry_run: If True, show plan without running
            config_filter: If specified, only run these specific configs
            retest_only: If True, only run configs that need retest
            force_new: If True, start fresh experiments ignoring existing ones
        """
        self.log(f"\n{'#'*80}")
        self.log("# ECPG ABLATION STUDY")
        self.log(f"# {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        if part:
            self.log(f"# Running PART {part} only")
        if config_filter:
            self.log(f"# Running configs: {', '.join(config_filter)}")
        if retest_only:
            self.log("# RETEST MODE: Only configs with video analysis")
        if force_new:
            self.log("# FORCE NEW: Ignoring existing experiments")
        self.log(f"{'#'*80}")
        
        # Create experiment list
        experiments = self.create_experiment_list(
            environments, part, config_filter, retest_only
        )
        
        # Show plan
        self.print_experiment_plan(experiments)
        
        if dry_run:
            self.log("\n[DRY RUN] Showing plan without executing")
            
            plan_file = self.run_dir / "experiment_plan.json"
            with open(plan_file, 'w', encoding='utf-8') as f:
                json.dump({
                    "experiments": experiments,
                    "base_config": BASE_CONFIG,
                    "ablation_configs": ABLATION_CONFIGS,
                    "environments": {k: v for k, v in ENVIRONMENTS.items() if k in environments},
                }, f, indent=2)
            
            self.log(f"Plan saved to: {plan_file}")
            return
        
        # Run experiments
        self.log(f"\nStarting {len(experiments)} experiments...")
        
        skipped_count = 0
        resumed_count = 0
        target_generation = BASE_CONFIG["NUM_GENERATIONS"] - 1
        
        for i, experiment in enumerate(experiments):
            self.log(f"\n[{i+1}/{len(experiments)}] {experiment['id']}")
            
            env_name = experiment["environment"]
            ablation_id = experiment["ablation_id"]
            
            # Skip check for existing experiments if force_new
            if not force_new:
                existing_dir = self._find_existing_experiment(env_name, ablation_id)
                if existing_dir:
                    current_gen = self._get_checkpoint_generation(existing_dir)
                    if current_gen >= target_generation:
                        self.log(f"  SKIPPING: Already complete (Gen {current_gen}/{target_generation})")
                        self.log(f"  Existing dir: {existing_dir.name}")
                        
                        experiment["status"] = "skipped_complete"
                        experiment["run_id"] = existing_dir.name
                        experiment["metrics"] = self._extract_metrics(
                            self.run_dir / experiment['id'],
                            env_name,
                            existing_dir.name
                        )
                        experiment["skipped_reason"] = f"Already complete at Gen {current_gen}"
                        
                        self.results["experiments"].append(experiment)
                        skipped_count += 1
                        
                        with open(self.results_file, 'w', encoding='utf-8') as f:
                            json.dump(self.results, f, indent=2)
                        
                        self.log(f"  Status: {experiment['status']}")
                        continue
                    else:
                        self.log(f"  Found incomplete experiment (Gen {current_gen}/{target_generation})")
                        self.log(f"  RESUMING from: {existing_dir.name}")
                        experiment["resume_from"] = existing_dir.name
                        resumed_count += 1
            
            result = self.run_single_experiment(experiment)
            
            self.results["experiments"].append(result)
            
            with open(self.results_file, 'w', encoding='utf-8') as f:
                json.dump(self.results, f, indent=2)
            
            self.log(f"  Status: {result['status']}")
        
        if skipped_count > 0 or resumed_count > 0:
            self.log(f"\n{'='*60}")
            if skipped_count > 0:
                self.log(f"Skipped {skipped_count} already-complete experiments")
            if resumed_count > 0:
                self.log(f"Resumed {resumed_count} incomplete experiments")
            self.log(f"{'='*60}")
        
        self._generate_summary_report()
        
        self.log(f"\n{'='*80}")
        self.log("ABLATION STUDY COMPLETE!")
        self.log(f"{'='*80}")
        self.log(f"Results: {self.results_file}")
        self.log(f"Log: {self.log_file}")
    
    def _generate_summary_report(self):
        """Generate summary report in Markdown format"""
        report_file = self.run_dir / "ablation_report.md"
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("# ECPG Ablation Study - Summary Report\n\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("## Configuration\n\n")
            f.write(f"- Generations: {BASE_CONFIG['NUM_GENERATIONS']}\n")
            f.write(f"- Population: {BASE_CONFIG['POPULATION_SIZE']}\n")
            f.write(f"- Episodes/eval: {BASE_CONFIG['EPISODES_PER_EVAL']}\n")
            f.write(f"- Video mode: {BASE_CONFIG['VIDEO_ANALYSIS_MODE']}\n\n")
            
            f.write("## Ablation Matrix\n\n")
            f.write("| Config | Demo | Elitism | AggrMut | Metrics | Video | MaxIter |\n")
            f.write("|--------|------|---------|---------|---------|-------|--------|\n")
            
            for config_id, config_info in ABLATION_CONFIGS.items():
                cfg = config_info["config"]
                demo = "1" if cfg.get("USE_DEMO_VIDEO", False) else "0"
                elite = "1" if cfg.get("ELITISM_ENABLED", False) else "0"
                aggr = "1" if cfg.get("AGGRESSIVE_MUTATION_ENABLED", False) else "0"
                metr = "1" if cfg.get("SHOW_DETAILED_METRICS", False) else "0"
                video = "1" if cfg.get("VIDEO_ANALYSIS_BY_LLM", False) else "0"
                maxiter = str(cfg.get("MAX_ITERATIONS_PER_POPULATION", 0))
                f.write(f"| {config_id} | {demo} | {elite} | {aggr} | {metr} | {video} | {maxiter} |\n")
            
            f.write("\n## Results\n\n")
            
            envs = {}
            for exp in self.results["experiments"]:
                env = exp["environment"]
                if env not in envs:
                    envs[env] = []
                envs[env].append(exp)
            
            for env_name, env_results in envs.items():
                env_info = ENVIRONMENTS.get(env_name, {})
                f.write(f"### {env_name}\n\n")
                f.write(f"PPO Baseline: {env_info.get('ppo_baseline', 'N/A')}\n\n")
                f.write("| Config | Status | Best Reward | Time (h) |\n")
                f.write("|--------|--------|-------------|----------|\n")
                
                for exp in env_results:
                    best = exp.get("metrics", {}).get("best_reward", "N/A")
                    time_h = exp.get("elapsed_time_hours", 0)
                    f.write(f"| {exp['ablation_id']} | {exp['status']} | {best} | {time_h:.2f} |\n")
                
                f.write("\n")
            
            f.write("## Feature Contribution Analysis\n\n")
            f.write("Compare each ablation (ab1, ab2, ab3, ab4) with 'prop' to measure individual contributions:\n\n")
            f.write("- Elitism contribution = prop_reward - ab1_reward\n")
            f.write("- Aggressive mutation contribution = prop_reward - ab2_reward\n")
            f.write("- Video analysis contribution = prop_reward - ab3_reward\n")
            f.write("- Iteration refinement contribution = prop_reward - ab4_reward\n\n")
        
        self.log(f"Report saved: {report_file}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='ECPG Ablation Study',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Run complete ablation study (all environments)
    python run_ablation_study.py
    
    # Single environment
    python run_ablation_study.py --env Reacher-v5
    
    # Show plan without running
    python run_ablation_study.py --dry-run
    
    # Run single config
    python run_ablation_study.py --config prop
    
    # Run multiple configs
    python run_ablation_study.py --configs prop,ab1,ab2,pod_rep
    
    # Run only configs that need retest (have video analysis)
    python run_ablation_study.py --retest-only
    
    # Force new experiments (ignore existing)
    python run_ablation_study.py --force-new
        """
    )
    
    parser.add_argument(
        '--env',
        type=str,
        choices=list(ENVIRONMENTS.keys()),
        help='Specific environment to test'
    )
    parser.add_argument(
        '--part',
        type=int,
        choices=[0, 1, 2, 3],
        help='Run only experiments from this part'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Show plan without running'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='ablation_results',
        help='Output directory'
    )
    parser.add_argument(
        '--config',
        type=str,
        choices=['BL', 'prop', 'ab1', 'ab2', 'ab3', 'ab4', 'pod_rep', 'metrics', 'full'],
        help='Run only specific config'
    )
    parser.add_argument(
        '--configs',
        type=str,
        help='Comma-separated list of configs (e.g., prop,ab1,ab2)'
    )
    parser.add_argument(
        '--retest-only',
        action='store_true',
        help='Only run configs that need retest (have video analysis)'
    )
    parser.add_argument(
        '--force-new',
        action='store_true',
        help='Force new experiments, ignoring existing ones'
    )
    
    args = parser.parse_args()
    
    # Determine environments
    if args.env:
        environments = [args.env]
    else:
        environments = list(ENVIRONMENTS.keys())
    
    # Parse config filter
    config_filter = None
    if args.config:
        config_filter = [args.config]
    elif args.configs:
        config_filter = [c.strip() for c in args.configs.split(',')]
    
    # Create and run ablation study
    study = AblationStudy(output_dir=args.output)
    
    try:
        study.run_ablation_study(
            environments=environments,
            part=args.part,
            dry_run=args.dry_run,
            config_filter=config_filter,
            retest_only=args.retest_only,
            force_new=args.force_new,
        )
    except KeyboardInterrupt:
        study.log("\n\nAblation study interrupted by user (Ctrl+C)")
        study.log("Results saved up to this point")


if __name__ == "__main__":
    main()
