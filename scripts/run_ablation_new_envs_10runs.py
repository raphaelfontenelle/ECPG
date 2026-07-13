#!/usr/bin/env python3
"""
ECPG New Environments Study - 10 Runs
=======================================

Run prop and pol_rep experiments on new environments:
- Pendulum-v1 (Classic Control - swing up pendulum)
- HalfCheetah-v5 (MuJoCo locomotion)

Configuration: 20 generations, MAX_ITERATIONS=2

Usage:
    python run_ablation_new_envs_10runs.py                    # Run all
    python run_ablation_new_envs_10runs.py --env Pendulum-v1
    python run_ablation_new_envs_10runs.py --env HalfCheetah-v5
    python run_ablation_new_envs_10runs.py --run 1            # Run specific run
    python run_ablation_new_envs_10runs.py --dry-run
"""

import argparse
import os
import sys
import json
import time
import subprocess
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path


# =============================================================================
# CONFIGURATION
# =============================================================================

BASE_CONFIG = {
    "NUM_GENERATIONS": 20,
    "POPULATION_SIZE": 18,
    "EPISODES_PER_EVAL": 21,
    "USE_PARALLEL": True,
    "MAX_WORKERS": 4,
    
    # Video configuration
    "VIDEO_ANALYSIS_BY_LLM": True,
    "VIDEO_ANALYSIS_EVERY_N": 1,
    "VIDEO_ANALYSIS_MODE": "median",
    
    # LLM configuration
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

# Only prop and pol_rep configurations (MAX_ITERATIONS=2 to match ablation study)
EXPERIMENT_CONFIGS = {
    "prop": {
        "name": "Progressive (prop)",
        "description": "Core features: elitism + aggressive mutation + video analysis + MAX_ITER=2",
        "config": {
            "USE_DEMO_VIDEO": False,
            "ELITISM_ENABLED": True,
            "ELITISM_COUNT": 2,
            "AGGRESSIVE_MUTATION_ENABLED": True,
            "AGGRESSIVE_MUTATION_COUNT": 2,
            "SHOW_DETAILED_METRICS": False,
            "VIDEO_ANALYSIS_BY_LLM": True,
            "MAX_ITERATIONS_PER_POPULATION": 2,  # Same as ablation study
        },
        "part": 1,
    },
    "pol_rep": {
        "name": "With Demo Video (pol_rep)",
        "description": "prop + demo video - uses reference video for guidance",
        "config": {
            "USE_DEMO_VIDEO": True,
            "ELITISM_ENABLED": True,
            "ELITISM_COUNT": 2,
            "AGGRESSIVE_MUTATION_ENABLED": True,
            "AGGRESSIVE_MUTATION_COUNT": 2,
            "SHOW_DETAILED_METRICS": False,
            "VIDEO_ANALYSIS_BY_LLM": True,
            "MAX_ITERATIONS_PER_POPULATION": 2,  # Same as ablation study
        },
        "part": 2,
    },
}

# New environments
ENVIRONMENTS = {
    "Pendulum-v1": {
        "type": "continuous",
        "difficulty": "easy",
        "category": "Classic Control",
        "success_threshold": -200.0,  # Good performance
        "excellent_threshold": -150.0,  # Excellent performance
        "max_reward": 0.0,  # Best possible (upright, no velocity, no torque)
        "min_reward": -16.27,  # Worst possible
        "description": "Swing up pendulum to upright position",
    },
    "HalfCheetah-v5": {
        "type": "continuous",
        "difficulty": "medium-hard",
        "category": "MuJoCo",
        "success_threshold": 3000.0,
        "excellent_threshold": 5000.0,
        "description": "Make cheetah run forward as fast as possible",
    },
}

CONFIG_ORDER = ["prop", "pol_rep"]


# =============================================================================
# STUDY CLASS
# =============================================================================

class NewEnvsStudy10Runs:
    """Manager for ECPG new environments experiments - 10 runs"""
    
    def __init__(self, output_dir: str = "new_envs_10runs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def log(self, message: str):
        """Log message with timestamp"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] {message}")
    
    def _build_command_args(self, env_name: str, config_id: str, config: Dict, run_id: str) -> List[str]:
        """Build command line arguments for main.py"""
        args = [
            sys.executable, str(Path(__file__).resolve().parent.parent / "src" / "main.py"),
            "--env", env_name,
            "--ollama",
            "--run-dir", f"outputs/{run_id}",
        ]
        
        # Evolution parameters
        args.extend(["--generations", str(config.get("NUM_GENERATIONS", 20))])
        args.extend(["--population", str(config.get("POPULATION_SIZE", 18))])
        
        # Video mode
        args.extend(["--video-mode", config.get("VIDEO_ANALYSIS_MODE", "median")])
        
        # Elitism
        if config.get("ELITISM_ENABLED", False):
            args.append("--elitism")
            args.extend(["--elitism-count", str(config.get("ELITISM_COUNT", 2))])
        else:
            args.append("--no-elitism")
        
        # Aggressive Mutation
        if config.get("AGGRESSIVE_MUTATION_ENABLED", False):
            args.append("--aggressive-mutation")
            args.extend(["--aggressive-mutation-count", str(config.get("AGGRESSIVE_MUTATION_COUNT", 2))])
        else:
            args.append("--no-aggressive-mutation")
        
        # Video Analysis
        if config.get("VIDEO_ANALYSIS_BY_LLM", False):
            args.append("--video-analysis")
        else:
            args.append("--no-video-analysis")
        
        # Max Iterations
        args.extend(["--max-iterations", str(config.get("MAX_ITERATIONS_PER_POPULATION", 2))])
        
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
        
        return args
    
    def run_single_experiment(self, env_name: str, config_id: str, run_num: int) -> Dict:
        """Run a single experiment"""
        config_info = EXPERIMENT_CONFIGS[config_id]
        full_config = {**BASE_CONFIG, **config_info["config"]}
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"{env_name}_{config_id}_run{run_num:02d}_{timestamp}"
        
        self.log(f"STARTING: {env_name} - {config_id} - Run {run_num:02d}")
        self.log(f"  Run ID: {run_id}")
        
        start_time = time.time()
        
        try:
            cmd_args = self._build_command_args(env_name, config_id, full_config, run_id)
            self.log(f"  Command: {' '.join(cmd_args[:10])}...")
            
            process = subprocess.Popen(
                cmd_args,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=str(Path(__file__).resolve().parent.parent),
            )
            
            stdout, _ = process.communicate(timeout=86400)  # 24h timeout
            
            elapsed = time.time() - start_time
            
            # Save output log
            output_dir = Path(f"outputs/{run_id}")
            if output_dir.exists():
                log_file = output_dir / "main_output.log"
                with open(log_file, 'w', encoding='utf-8') as f:
                    f.write(stdout)
            
            if process.returncode == 0:
                status = "completed"
                self.log(f"  COMPLETED in {elapsed/3600:.2f} hours")
            else:
                status = "failed"
                self.log(f"  FAILED after {elapsed/3600:.2f} hours")
            
            return {
                "env_name": env_name,
                "config_id": config_id,
                "run_num": run_num,
                "run_id": run_id,
                "status": status,
                "elapsed_hours": elapsed / 3600,
            }
            
        except Exception as e:
            elapsed = time.time() - start_time
            self.log(f"  ERROR: {e}")
            return {
                "env_name": env_name,
                "config_id": config_id,
                "run_num": run_num,
                "run_id": run_id,
                "status": "error",
                "error": str(e),
                "elapsed_hours": elapsed / 3600,
            }
    
    def run_study(
        self,
        environments: List[str],
        run_num: Optional[int] = None,
        n_runs: int = 10,
        dry_run: bool = False,
    ):
        """Run the complete study"""
        self.log(f"\n{'#'*80}")
        self.log("# ECPG NEW ENVIRONMENTS STUDY - 10 RUNS")
        self.log(f"# {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self.log(f"# Environments: {', '.join(environments)}")
        self.log(f"# Configs: {', '.join(CONFIG_ORDER)}")
        self.log(f"# Runs: {run_num if run_num else f'1-{n_runs}'}")
        self.log(f"{'#'*80}")
        
        # Calculate total experiments
        runs_to_do = [run_num] if run_num else list(range(1, n_runs + 1))
        total_exp = len(environments) * len(CONFIG_ORDER) * len(runs_to_do)
        
        self.log(f"\nTotal experiments: {total_exp}")
        self.log(f"  {len(environments)} environments x {len(CONFIG_ORDER)} configs x {len(runs_to_do)} runs")
        
        if dry_run:
            self.log("\n[DRY RUN] Showing plan without executing")
            for env_name in environments:
                for config_id in CONFIG_ORDER:
                    for r in runs_to_do:
                        self.log(f"  Would run: {env_name}_{config_id}_run{r:02d}")
            return
        
        # Run experiments
        results = []
        exp_num = 0
        
        for r in runs_to_do:
            self.log(f"\n{'='*60}")
            self.log(f"RUN {r:02d}/{n_runs}")
            self.log(f"{'='*60}")
            
            for env_name in environments:
                for config_id in CONFIG_ORDER:
                    exp_num += 1
                    self.log(f"\n[{exp_num}/{total_exp}] {env_name} - {config_id} - Run {r:02d}")
                    
                    result = self.run_single_experiment(env_name, config_id, r)
                    results.append(result)
                    
                    # Save intermediate results
                    results_file = self.output_dir / "results.json"
                    with open(results_file, 'w') as f:
                        json.dump(results, f, indent=2)
        
        self.log(f"\n{'='*80}")
        self.log("STUDY COMPLETE!")
        self.log(f"Results saved to: {self.output_dir / 'results.json'}")
        self.log(f"{'='*80}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='ECPG New Environments Study - 10 Runs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        '--env',
        type=str,
        choices=list(ENVIRONMENTS.keys()),
        help='Specific environment to test'
    )
    parser.add_argument(
        '--run',
        type=int,
        choices=list(range(1, 11)),
        help='Run specific run number (1-10)'
    )
    parser.add_argument(
        '--n-runs',
        type=int,
        default=10,
        help='Total number of runs (default: 10)'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Show plan without running'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='new_envs_10runs',
        help='Output directory'
    )
    
    args = parser.parse_args()
    
    if args.env:
        environments = [args.env]
    else:
        environments = list(ENVIRONMENTS.keys())
    
    study = NewEnvsStudy10Runs(output_dir=args.output)
    
    try:
        study.run_study(
            environments=environments,
            run_num=args.run,
            n_runs=args.n_runs,
            dry_run=args.dry_run,
        )
    except KeyboardInterrupt:
        study.log("\n\nStudy interrupted by user (Ctrl+C)")


if __name__ == "__main__":
    main()
