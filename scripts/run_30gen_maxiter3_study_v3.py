#!/usr/bin/env python3
"""
ECPG New Environments Study - 30gen maxiter3 (v3 - 30 runs)
==============================================================

Run prop and pod_rep experiments on MuJoCo environments:
- Swimmer-v5 (3-link swimming robot)
- Pendulum-v1 (Classic control - swing up)
- HalfCheetah-v5 (Complex locomotion)

Configuration: 30 generations, MAX_ITERATIONS=3, population=21, 20 RUNS

Based on advisor's whiteboard configuration table:

| Feature              | prop | pod_rep |
|----------------------|------|---------|
| Demo Video           | 0    | 1       |
| Elitism              | 1    | 1       |
| Aggr. Mut.           | 1    | 1       |
| Task-specific Metrics| 0    | 0       |
| Video Analysis       | 1    | 1       |
| MAX_ITERATIONS       | 3    | 3       |

Usage:
    python run_30gen_maxiter3_study_v2.py --part 1              # Run part 1 only
    python run_30gen_maxiter3_study_v2.py --part 21             # Run part 21 (runs 11-15)
    python run_30gen_maxiter3_study_v2.py --env Swimmer-v5      # Single environment
    python run_30gen_maxiter3_study_v2.py --config prop         # Single config
    python run_30gen_maxiter3_study_v2.py --dry-run             # Show plan
    python run_30gen_maxiter3_study_v2.py --run 15              # Single run number
    python run_30gen_maxiter3_study_v2.py --runs 11,12,13       # Specific runs

Server distribution for runs 1-10 (original):
    part=1:  <cluster-node> GPU0 (Swimmer prop 1-5)
    part=2:  <cluster-node> GPU1 (Swimmer prop 6-10)
    part=3:  <cluster-node> (Swimmer pod_rep 1-5)
    part=4:  <cluster-node> (Swimmer pod_rep 6-10)
    part=5:  <cluster-node> (Pendulum prop 1-5) - CUIDADO: usar porta 11436
    part=6:  <cluster-node> (Pendulum prop 6-10)
    part=7:  <cluster-node> (Pendulum pod_rep 1-5)
    part=8:  <cluster-node> (Pendulum pod_rep 6-10) - após part 3
    part=9:  <cluster-node> (HalfCheetah prop 1-5) - CUIDADO: usar porta 11436
    part=10: <cluster-node> (HalfCheetah prop 6-10) - após part 6
    part=11: <cluster-node> (HalfCheetah pod_rep 1-5) - após part 4
    part=12: <cluster-node> (HalfCheetah pod_rep 6-10) - após part 7

Server distribution for runs 11-20 (NEW):
    part=21: <cluster-node> GPU0 (Swimmer prop 11-15)
    part=22: <cluster-node> GPU1 (Swimmer prop 16-20)
    part=23: <cluster-node> (Swimmer pod_rep 11-15)
    part=24: <cluster-node> (Swimmer pod_rep 16-20)
    part=25: <cluster-node> (Pendulum prop 11-15)
    part=26: <cluster-node> (Pendulum prop 16-20)
    part=27: <cluster-node> (Pendulum pod_rep 11-15) - após part 23
    part=28: <cluster-node> (Pendulum pod_rep 16-20) - após part 24
    part=29: <cluster-node> GPU0 (HalfCheetah prop 11-15) - após part 21
    part=30: <cluster-node> GPU1 (HalfCheetah prop 16-20) - após part 22
    part=31: <cluster-node> (HalfCheetah pod_rep 11-15) - após part 25
    part=32: <cluster-node> (HalfCheetah pod_rep 16-20) - após part 26
"""

import argparse
import os
import sys
import json
import time
import subprocess
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from pathlib import Path


# =============================================================================
# STUDY CONFIGURATION - 30gen maxiter3
# =============================================================================

BASE_CONFIG = {
    "NUM_GENERATIONS": 30,
    "POPULATION_SIZE": 21,
    "EPISODES_PER_EVAL": 21,  # Median-based evaluation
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


# =============================================================================
# EXPERIMENT CONFIGURATIONS (from advisor's whiteboard)
# =============================================================================
# 
# | Feature              | prop | pod_rep |
# |----------------------|------|---------|
# | Demo Video           | 0    | 1       |
# | Elitism              | 1    | 1       |
# | Aggr. Mut.           | 1    | 1       |
# | Task-specific Metrics| 0    | 0       |  <-- IMPORTANT: Both OFF!
# | Video Analysis       | 1    | 1       |
# | MAX_ITERATIONS       | 3    | 3       |
# =============================================================================

EXPERIMENT_CONFIGS = {
    "prop": {
        "name": "Progressive (prop)",
        "description": "Core features: elitism + aggressive mutation + video analysis (NO demo video)",
        "config": {
            "USE_DEMO_VIDEO": False,           # OFF
            "ELITISM_ENABLED": True,           # ON
            "ELITISM_COUNT": 2,
            "AGGRESSIVE_MUTATION_ENABLED": True,  # ON
            "AGGRESSIVE_MUTATION_COUNT": 2,
            "SHOW_DETAILED_METRICS": False,    # OFF - Task-specific Metrics
            "VIDEO_ANALYSIS_BY_LLM": True,     # ON
            "MAX_ITERATIONS_PER_POPULATION": 3,  # 3 for this study
        },
        # Part assignments - runs 1-10 (original) + runs 11-20 + runs 21-30 (new)
        "parts": {
            "Swimmer-v5": {(1, 5): 1, (6, 10): 2, (11, 15): 21, (16, 20): 22, (21, 25): 41, (26, 30): 42},
            "Pendulum-v1": {(1, 5): 5, (6, 10): 6, (11, 15): 25, (16, 20): 26, (21, 25): 43, (26, 30): 44},
            "HalfCheetah-v5": {(1, 5): 9, (6, 10): 10, (11, 15): 29, (16, 20): 30, (21, 25): 45, (26, 30): 46},
        },
    },
    "pod_rep": {
        "name": "With Demo Video (pod_rep)",
        "description": "prop + demo video - uses reference video for guidance",
        "config": {
            "USE_DEMO_VIDEO": True,            # ON - This is the difference!
            "ELITISM_ENABLED": True,           # ON
            "ELITISM_COUNT": 2,
            "AGGRESSIVE_MUTATION_ENABLED": True,  # ON
            "AGGRESSIVE_MUTATION_COUNT": 2,
            "SHOW_DETAILED_METRICS": False,    # OFF - Task-specific Metrics
            "VIDEO_ANALYSIS_BY_LLM": True,     # ON
            "MAX_ITERATIONS_PER_POPULATION": 3,  # 3 for this study
        },
        "parts": {
            "Swimmer-v5": {(1, 5): 3, (6, 10): 4, (11, 15): 23, (16, 20): 24, (21, 25): 47, (26, 30): 48},
            "Pendulum-v1": {(1, 5): 7, (6, 10): 8, (11, 15): 27, (16, 20): 28, (21, 25): 49, (26, 30): 50},
            "HalfCheetah-v5": {(1, 5): 11, (6, 10): 12, (11, 15): 31, (16, 20): 32, (21, 25): 51, (26, 30): 52},
        },
    },
}


# =============================================================================
# ENVIRONMENTS
# =============================================================================

ENVIRONMENTS = {
    "Swimmer-v5": {
        "type": "continuous",
        "difficulty": "medium",
        "category": "MuJoCo Locomotion",
        "description": "3-link swimming robot",
        "ppo_baseline": 322.68,
        "ppo_std": 64.61,
    },
    "Pendulum-v1": {
        "type": "continuous",
        "difficulty": "easy",
        "category": "Classic Control",
        "description": "Swing up and balance inverted pendulum",
        "ppo_baseline": -307.13,
        "ppo_std": 182.73,
    },
    "HalfCheetah-v5": {
        "type": "continuous",
        "difficulty": "hard",
        "category": "MuJoCo Locomotion",
        "description": "Planar cheetah robot - complex locomotion",
        "ppo_baseline": 5017.64,
        "ppo_std": 1238.50,
    },
}

# Order of configs to run
CONFIG_ORDER = ["prop", "pod_rep"]

# Number of runs per environment/config - NOW 30!
N_RUNS = 30


# =============================================================================
# STUDY CLASS
# =============================================================================

class NewEnvsStudy30Gen:
    """Manager for ECPG 30gen maxiter3 experiments - 30 runs version"""
    
    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.start_time = datetime.now()
        
    def log(self, message: str):
        """Log message with timestamp"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] {message}")
    
    def get_part_for_run(self, config_id: str, env_name: str, run_num: int) -> int:
        """Get the part number for a specific run"""
        config = EXPERIMENT_CONFIGS[config_id]
        parts = config.get("parts", {}).get(env_name, {})
        
        for (start, end), part in parts.items():
            if start <= run_num <= end:
                return part
        
        return 9999  # Default: don't run
    
    def _build_command_args(self, env_name: str, config_id: str, config: Dict, run_id: str, resume: bool = False) -> List[str]:
        """Build command line arguments for main.py
        
        IMPORTANT: These CLI arguments OVERRIDE config.py settings!
        """
        args = [
            sys.executable, str(Path(__file__).resolve().parent.parent / "src" / "main.py"),
            "--env", env_name,
            "--ollama",
            "--run-dir", f"outputs/{run_id}",
        ]
        
        # Resume from checkpoint if requested
        if resume:
            args.append("--resume")
        
        # Evolution parameters (from BASE_CONFIG)
        args.extend(["--generations", str(BASE_CONFIG["NUM_GENERATIONS"])])
        args.extend(["--population", str(BASE_CONFIG["POPULATION_SIZE"])])
        
        # Video mode
        args.extend(["--video-mode", BASE_CONFIG["VIDEO_ANALYSIS_MODE"]])
        
        # Elitism - EXPLICIT FLAG
        if config.get("ELITISM_ENABLED", False):
            args.append("--elitism")
            args.extend(["--elitism-count", str(config.get("ELITISM_COUNT", 2))])
        else:
            args.append("--no-elitism")
        
        # Aggressive Mutation - EXPLICIT FLAG
        if config.get("AGGRESSIVE_MUTATION_ENABLED", False):
            args.append("--aggressive-mutation")
            args.extend(["--aggressive-mutation-count", str(config.get("AGGRESSIVE_MUTATION_COUNT", 2))])
        else:
            args.append("--no-aggressive-mutation")
        
        # Video Analysis - EXPLICIT FLAG
        if config.get("VIDEO_ANALYSIS_BY_LLM", False):
            args.append("--video-analysis")
        else:
            args.append("--no-video-analysis")
        
        # Max Iterations - EXPLICIT VALUE
        args.extend(["--max-iterations", str(config.get("MAX_ITERATIONS_PER_POPULATION", 3))])
        
        # =========================================================
        # CRITICAL FLAGS - These MUST match advisor's table!
        # =========================================================
        
        # Detailed Metrics (Task-specific) - ALWAYS OFF for both configs!
        if config.get("SHOW_DETAILED_METRICS", False):
            args.append("--detailed-metrics")
        else:
            args.append("--no-detailed-metrics")  # FORCES OFF
        
        # Demo Video - OFF for prop, ON for pod_rep
        if config.get("USE_DEMO_VIDEO", False):
            args.append("--demo-video")
        else:
            args.append("--no-demo-video")  # FORCES OFF for prop
        
        return args
    
    def _find_existing_experiment(self, env_name: str, config_id: str, run_num: int) -> Optional[Tuple[str, int]]:
        """Find existing incomplete experiment directory and its current generation
        
        BUG FIX: Uses "generation" field (not "current_generation")
        """
        pattern = f"{env_name}_{config_id}_30gen_run{run_num:02d}_*"
        existing_dirs = list(Path("outputs").glob(pattern))
        
        for exp_dir in sorted(existing_dirs, reverse=True):  # Most recent first
            checkpoint_file = exp_dir / "checkpoints" / "experiment_state.json"
            if checkpoint_file.exists():
                try:
                    with open(checkpoint_file, 'r') as f:
                        state = json.load(f)
                    
                    # BUG FIX: Try both field names for compatibility
                    current_gen = state.get("generation", state.get("current_generation", 0))
                    target_gen = BASE_CONFIG["NUM_GENERATIONS"]
                    
                    # Check if incomplete (generation < 29 means not done)
                    if current_gen < target_gen - 1:
                        return (exp_dir.name, current_gen)
                    else:
                        # Already complete (generation >= 29)
                        return (exp_dir.name, -1)  # -1 means complete
                except Exception as e:
                    self.log(f"  Warning: Could not read checkpoint: {e}")
                    pass
        
        return None  # No existing experiment
    
    def run_single_experiment(self, env_name: str, config_id: str, run_num: int) -> Dict:
        """Run a single experiment"""
        config_info = EXPERIMENT_CONFIGS[config_id]
        full_config = {**BASE_CONFIG, **config_info["config"]}
        
        # Check for existing experiment
        existing = self._find_existing_experiment(env_name, config_id, run_num)
        resume = False
        
        if existing:
            run_id, current_gen = existing
            if current_gen == -1:
                # Already complete, skip
                self.log(f"")
                self.log(f"{'='*60}")
                self.log(f"SKIPPING: {env_name} - {config_id} - Run {run_num:02d}")
                self.log(f"  Already complete: {run_id}")
                self.log(f"{'='*60}")
                return {
                    "env_name": env_name,
                    "config_id": config_id,
                    "run_num": run_num,
                    "run_id": run_id,
                    "status": "skipped_complete",
                    "elapsed_hours": 0,
                }
            else:
                # Incomplete, resume
                resume = True
                self.log(f"")
                self.log(f"{'='*60}")
                self.log(f"RESUMING: {env_name} - {config_id} - Run {run_num:02d}")
                self.log(f"  Existing: {run_id} (Gen {current_gen}/{BASE_CONFIG['NUM_GENERATIONS']})")
        else:
            # New experiment
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_id = f"{env_name}_{config_id}_30gen_run{run_num:02d}_{timestamp}"
            self.log(f"")
            self.log(f"{'='*60}")
            self.log(f"STARTING: {env_name} - {config_id} - Run {run_num:02d}")
        
        self.log(f"  Run ID: {run_id}")
        self.log(f"  Demo Video: {'ON' if full_config['USE_DEMO_VIDEO'] else 'OFF'}")
        self.log(f"  Task Metrics: {'ON' if full_config['SHOW_DETAILED_METRICS'] else 'OFF'}")
        self.log(f"  MAX_ITERATIONS: {full_config['MAX_ITERATIONS_PER_POPULATION']}")
        self.log(f"  Resume: {'YES' if resume else 'NO'}")
        self.log(f"{'='*60}")
        
        start_time = time.time()
        
        try:
            cmd_args = self._build_command_args(env_name, config_id, full_config, run_id, resume=resume)
            self.log(f"  Command: {' '.join(cmd_args[:20])}...")
            
            # Run main.py
            process = subprocess.Popen(
                cmd_args,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=str(Path(__file__).resolve().parent.parent),
            )
            
            # Stream output
            for line in iter(process.stdout.readline, ''):
                print(line, end='')
            
            process.wait()
            
            elapsed = time.time() - start_time
            
            if process.returncode == 0:
                status = "completed"
                self.log(f"  COMPLETED in {elapsed/3600:.2f} hours")
            else:
                status = "failed"
                self.log(f"  FAILED after {elapsed/3600:.2f} hours (exit code: {process.returncode})")
            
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
        configs: List[str],
        part: Optional[int] = None,
        runs: Optional[List[int]] = None,
        dry_run: bool = False,
    ):
        """Run the study"""
        
        self.log(f"\n{'#'*80}")
        self.log(f"# ECPG 30gen maxiter3 Study (v3 - 30 runs)")
        self.log(f"# {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self.log(f"# Environments: {', '.join(environments)}")
        self.log(f"# Configs: {', '.join(configs)}")
        self.log(f"# Part filter: {part if part else 'ALL'}")
        self.log(f"# Runs: {runs if runs else f'1-{N_RUNS}'}")
        self.log(f"{'#'*80}")
        
        # Print configuration table
        self._print_config_table()
        
        # Build experiment list
        runs_to_do = runs if runs else list(range(1, N_RUNS + 1))
        experiments = []
        
        for env_name in environments:
            for config_id in configs:
                for run_num in runs_to_do:
                    exp_part = self.get_part_for_run(config_id, env_name, run_num)
                    
                    if part is not None and exp_part != part:
                        continue
                    
                    experiments.append({
                        "env_name": env_name,
                        "config_id": config_id,
                        "run_num": run_num,
                        "part": exp_part,
                    })
        
        self.log(f"\nExperiments to run: {len(experiments)}")
        
        if dry_run:
            self.log("\n[DRY RUN] Showing plan without executing:\n")
            for exp in experiments:
                self.log(f"  Part {exp['part']:2d}: {exp['env_name']} - {exp['config_id']} - Run {exp['run_num']:02d}")
            return
        
        if len(experiments) == 0:
            self.log("\nNo experiments match the criteria!")
            return
        
        # Run experiments
        results = []
        for i, exp in enumerate(experiments):
            self.log(f"\n[{i+1}/{len(experiments)}]")
            result = self.run_single_experiment(
                exp["env_name"],
                exp["config_id"],
                exp["run_num"]
            )
            results.append(result)
            
            # Save intermediate results
            results_file = self.output_dir / "30gen_study_results.json"
            with open(results_file, 'w') as f:
                json.dump(results, f, indent=2)
        
        self.log(f"\n{'='*80}")
        self.log("STUDY COMPLETE!")
        self.log(f"Results saved to: {results_file}")
        self.log(f"{'='*80}")
    
    def _print_config_table(self):
        """Print configuration comparison table"""
        self.log("\nCONFIGURATION TABLE (from advisor's whiteboard):")
        self.log("-" * 60)
        self.log(f"{'Feature':<25} {'prop':>10} {'pod_rep':>10}")
        self.log("-" * 60)
        
        features = [
            ("Demo Video", "USE_DEMO_VIDEO"),
            ("Elitism", "ELITISM_ENABLED"),
            ("Aggr. Mutation", "AGGRESSIVE_MUTATION_ENABLED"),
            ("Task-specific Metrics", "SHOW_DETAILED_METRICS"),
            ("Video Analysis", "VIDEO_ANALYSIS_BY_LLM"),
            ("MAX_ITERATIONS", "MAX_ITERATIONS_PER_POPULATION"),
        ]
        
        for feature_name, config_key in features:
            prop_val = EXPERIMENT_CONFIGS["prop"]["config"].get(config_key, "?")
            pod_val = EXPERIMENT_CONFIGS["pod_rep"]["config"].get(config_key, "?")
            
            if isinstance(prop_val, bool):
                prop_val = "ON" if prop_val else "OFF"
            if isinstance(pod_val, bool):
                pod_val = "ON" if pod_val else "OFF"
            
            self.log(f"{feature_name:<25} {str(prop_val):>10} {str(pod_val):>10}")
        
        self.log("-" * 60)
        self.log(f"{'Generations':<25} {BASE_CONFIG['NUM_GENERATIONS']:>10} {BASE_CONFIG['NUM_GENERATIONS']:>10}")
        self.log(f"{'Population':<25} {BASE_CONFIG['POPULATION_SIZE']:>10} {BASE_CONFIG['POPULATION_SIZE']:>10}")
        self.log("-" * 60)


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='ECPG 30gen maxiter3 Study (v3 - 30 runs)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Run all experiments for part 1 (Swimmer prop 1-5)
    python run_30gen_maxiter3_study_v2.py --part 1
    
    # Run part 21 (Swimmer prop 11-15)
    python run_30gen_maxiter3_study_v2.py --part 21
    
    # Single environment
    python run_30gen_maxiter3_study_v2.py --env Swimmer-v5 --part 1
    
    # Single config
    python run_30gen_maxiter3_study_v2.py --config prop --part 1
    
    # Specific runs
    python run_30gen_maxiter3_study_v2.py --runs 11,12,13 --part 21
    
    # Show plan without running
    python run_30gen_maxiter3_study_v2.py --dry-run
        """
    )
    
    parser.add_argument(
        '--env',
        type=str,
        choices=list(ENVIRONMENTS.keys()),
        help='Specific environment to test'
    )
    parser.add_argument(
        '--config',
        type=str,
        choices=list(EXPERIMENT_CONFIGS.keys()),
        help='Specific config to run'
    )
    parser.add_argument(
        '--part',
        type=int,
        help='Run only experiments assigned to this part number'
    )
    parser.add_argument(
        '--run',
        type=int,
        choices=list(range(1, N_RUNS + 1)),
        help=f'Run specific run number (1-{N_RUNS})'
    )
    parser.add_argument(
        '--runs',
        type=str,
        help='Comma-separated list of run numbers (e.g., 1,2,3 or 11,12,13)'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Show plan without running'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='outputs',
        help='Output directory'
    )
    
    args = parser.parse_args()
    
    # Determine environments
    if args.env:
        environments = [args.env]
    else:
        environments = list(ENVIRONMENTS.keys())
    
    # Determine configs
    if args.config:
        configs = [args.config]
    else:
        configs = CONFIG_ORDER
    
    # Determine runs
    runs = None
    if args.run:
        runs = [args.run]
    elif args.runs:
        runs = [int(r.strip()) for r in args.runs.split(',')]
    
    # Create and run study
    study = NewEnvsStudy30Gen(output_dir=args.output)
    
    try:
        study.run_study(
            environments=environments,
            configs=configs,
            part=args.part,
            runs=runs,
            dry_run=args.dry_run,
        )
    except KeyboardInterrupt:
        study.log("\n\nStudy interrupted by user (Ctrl+C)")


if __name__ == "__main__":
    main()
