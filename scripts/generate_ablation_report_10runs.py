#!/usr/bin/env python3
"""
ECPG Ablation Study - 10 Runs Aggregated Report Generator
============================================================
Generates comprehensive Word report aggregating results from 10 independent runs.
Calculates mean and standard deviation for each configuration.

Structure expected:
    ablation_studies/
        run_01/
            LunarLander-v3_BL_XXXXXXXX/
            LunarLander-v3_prop_XXXXXXXX/
            ...
        run_02/
        ...
        run_10/

Usage:
    python generate_ablation_report_10runs.py
    python generate_ablation_report_10runs.py --input ablation_studies
    python generate_ablation_report_10runs.py --ppo-input ppo_baselines
"""

from docx import Document
from docx.shared import Inches, Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from pathlib import Path
from datetime import datetime
import json
import argparse
import statistics
from typing import Dict, List, Optional, Tuple
import os

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np


# ============================================================================
# CONFIGURATION
# ============================================================================

ABLATION_CONFIGS = {
    "BL": {
        "name": "Baseline",
        "description": "All features disabled",
        "short": "BL",
    },
    "prop": {
        "name": "Progressive",
        "description": "Core features: elitism + aggr_mut + video",
        "short": "prop",
    },
    "ab1": {
        "name": "No Elitism",
        "description": "prop without elitism",
        "short": "ab1",
        "tests": "Elitism",
    },
    "ab2": {
        "name": "No Aggr. Mutation",
        "description": "prop without aggressive mutation",
        "short": "ab2",
        "tests": "Aggressive Mutation",
    },
    "ab3": {
        "name": "No Video Analysis",
        "description": "prop without video analysis",
        "short": "ab3",
        "tests": "Video Analysis",
    },
    "ab4": {
        "name": "No Iterations",
        "description": "prop without iteration refinement",
        "short": "ab4",
        "tests": "Iteration Refinement",
    },
    "pod_rep": {
        "name": "With Demo Video",
        "description": "prop + demo video",
        "short": "pod_rep",
    },
    "metrics": {
        "name": "With Task Metrics",
        "description": "prop + detailed metrics",
        "short": "metrics",
    },
    "full": {
        "name": "Full System",
        "description": "All features enabled",
        "short": "full",
    },
}

CONFIG_ORDER = ["BL", "prop", "ab1", "ab2", "ab3", "ab4", "pod_rep", "metrics", "full"]

FEATURE_MATRIX = {
    "Demo Video":       {"BL": 0, "prop": 0, "ab1": 0, "ab2": 0, "ab3": 0, "ab4": 0, "pod_rep": 1, "metrics": 0, "full": 1},
    "Elitism":          {"BL": 0, "prop": 1, "ab1": 0, "ab2": 1, "ab3": 1, "ab4": 1, "pod_rep": 1, "metrics": 1, "full": 1},
    "Aggr. Mutation":   {"BL": 0, "prop": 1, "ab1": 1, "ab2": 0, "ab3": 1, "ab4": 1, "pod_rep": 1, "metrics": 1, "full": 1},
    "Task Metrics":     {"BL": 0, "prop": 0, "ab1": 0, "ab2": 0, "ab3": 0, "ab4": 0, "pod_rep": 0, "metrics": 1, "full": 1},
    "Video Analysis":   {"BL": 0, "prop": 1, "ab1": 1, "ab2": 1, "ab3": 0, "ab4": 1, "pod_rep": 1, "metrics": 1, "full": 1},
    "MAX_ITERATIONS":   {"BL": 0, "prop": 2, "ab1": 2, "ab2": 2, "ab3": 2, "ab4": 0, "pod_rep": 2, "metrics": 2, "full": 2},
}

ENVIRONMENTS = {
    "LunarLander-v3": {
        "success_threshold": 200.0,
        "higher_is_better": True,
    },
    "Reacher-v5": {
        "success_threshold": -5.0,
        "higher_is_better": True,
    },
}


# ============================================================================
# DATA EXTRACTION
# ============================================================================

def extract_best_reward_from_checkpoint(exp_dir: Path) -> Optional[float]:
    """Extract best reward from experiment checkpoint"""
    checkpoint_file = exp_dir / "checkpoints" / "experiment_state.json"
    
    if not checkpoint_file.exists():
        # Try alternative paths
        for subdir in exp_dir.iterdir():
            if subdir.is_dir():
                alt_checkpoint = subdir / "checkpoints" / "experiment_state.json"
                if alt_checkpoint.exists():
                    checkpoint_file = alt_checkpoint
                    break
    
    if not checkpoint_file.exists():
        return None
    
    try:
        with open(checkpoint_file) as f:
            data = json.load(f)
        
        # Try direct best_reward_ever
        if 'best_reward_ever' in data and data['best_reward_ever'] is not None:
            return float(data['best_reward_ever'])
        
        # Calculate from all_generations
        gens = data.get('all_generations', [])
        all_rewards = []
        for g in gens:
            if g is None:
                continue
            for p in g:
                if p is None:
                    continue
                r = p.get('reward')
                if r is not None and r != float('-inf') and r != float('inf'):
                    all_rewards.append(float(r))
        
        if all_rewards:
            return max(all_rewards)
        
        return None
        
    except Exception as e:
        print(f"  Error reading {checkpoint_file}: {e}")
        return None



def extract_reward_from_results_json(results_json: Path, env_name: str, config_id: str) -> Optional[float]:
    """Extract best reward from consolidated results.json"""
    if not results_json.exists():
        return None
    
    # Mapeamento de config_id para ablation_name no results.json
    CONFIG_TO_ABLATION = {
        'BL': 'Baseline',
        'prop': 'Progressive',
        'ab1': 'Ablation 1 (no elitism)',
        'ab2': 'Ablation 2 (no aggr_mut)',
        'ab3': 'Ablation 3 (no video)',
        'ab4': 'Ablation 4 (no iterations)',
        'pod_rep': 'Reproducibility (with demo)',
        'metrics': 'Task-specific Metrics',
        'full': 'Full System',
    }
    
    ablation_name = CONFIG_TO_ABLATION.get(config_id)
    if not ablation_name:
        return None
    
    try:
        with open(results_json) as f:
            data = json.load(f)
        
        for exp in data.get('experiments', []):
            if exp.get('environment') == env_name and exp.get('ablation_name') == ablation_name:
                metrics = exp.get('metrics') or {}
                
                # Formato run_01: metrics.best_reward_ever
                if 'best_reward_ever' in metrics:
                    return float(metrics['best_reward_ever'])
                
                # Formato runs 02-10: extrair de generations
                gens = metrics.get('generations', []) or []
                best_overall = float('-inf')
                for gen in gens:
                    for pop in gen.get('populations', []) or []:
                        for it in pop.get('iterations', []) or []:
                            results = it.get('results', {}) or {}
                            if 'best' in results:
                                best_overall = max(best_overall, results['best'])
                
                if best_overall != float('-inf'):
                    return best_overall
        
        return None
    except Exception as e:
        return None


def find_experiment_dir(run_dir: Path, env_name: str, config_id: str) -> Optional[Path]:
    """Find experiment directory for given environment and config"""
    pattern_with_ts = f"{env_name}_{config_id}_"
    pattern_exact = f"{env_name}_{config_id}"
    
    for item in run_dir.iterdir():
        if item.is_dir():
            if item.name.startswith(pattern_with_ts) or item.name == pattern_exact:
                return item
    
    # Also check in subdirectories (ablation_XXXXXXXX folders)
    for subdir in run_dir.iterdir():
        if subdir.is_dir() and subdir.name.startswith("ablation_"):
            for item in subdir.iterdir():
                if item.is_dir():
                    if item.name.startswith(pattern_with_ts) or item.name == pattern_exact:
                        return item
    
    return None


def load_all_runs(base_dir: Path, n_runs: int = 10) -> Dict:
    """
    Load results from all runs.
    
    Returns:
        {
            "LunarLander-v3": {
                "BL": [reward1, reward2, ...],
                "prop": [...],
                ...
            },
            "Reacher-v5": {...}
        }
    """
    results = {env: {config: [] for config in CONFIG_ORDER} for env in ENVIRONMENTS}
    
    for run_id in range(1, n_runs + 1):
        run_dir = base_dir / f"run_{run_id:02d}"
        
        if not run_dir.exists():
            print(f"  Run {run_id:02d}: Not found")
            continue
        
        print(f"  Run {run_id:02d}: ", end="")
        run_count = 0
        
        # Try to load from results.json first (runs 02-10 format)
        results_json = None
        for subdir in run_dir.iterdir():
            if subdir.is_dir() and subdir.name.startswith("ablation_"):
                rj = subdir / "results.json"
                if rj.exists():
                    results_json = rj
                    break
        
        for env_name in ENVIRONMENTS:
            for config_id in CONFIG_ORDER:
                reward = None
                
                # First try results.json
                if results_json:
                    reward = extract_reward_from_results_json(results_json, env_name, config_id)
                
                # Fallback to checkpoint
                if reward is None:
                    exp_dir = find_experiment_dir(run_dir, env_name, config_id)
                    if exp_dir:
                        reward = extract_best_reward_from_checkpoint(exp_dir)
                
                if reward is not None:
                    results[env_name][config_id].append(reward)
                    run_count += 1
        
        print(f"{run_count} experiments loaded")
    
    return results


def load_ppo_results(ppo_dir: Path) -> Dict:
    """
    Load PPO baseline results from summary files.
    
    Returns:
        {
            "LunarLander-v3": {"mean": X, "std": Y, "medians": [...]},
            "Reacher-v5": {...}
        }
    """
    results = {}
    
    for env_name in ENVIRONMENTS:
        summary_file = ppo_dir / env_name / "summary.json"
        
        if summary_file.exists():
            try:
                with open(summary_file) as f:
                    data = json.load(f)
                results[env_name] = {
                    "mean": data.get("mean_of_medians", data.get("mean_of_means")),
                    "std": data.get("std_of_medians", data.get("std_of_means")),
                    "medians": data.get("all_medians", data.get("all_means", [])),
                    "n_runs": data.get("n_runs", len(data.get("all_medians", []))),
                }
            except Exception as e:
                print(f"  Error loading PPO results for {env_name}: {e}")
    
    return results


# ============================================================================
# STATISTICS
# ============================================================================

def calculate_aggregated_stats(results: Dict) -> Dict:
    """
    Calculate mean and std for each configuration.
    
    Returns:
        {
            "LunarLander-v3": {
                "BL": {"mean": X, "std": Y, "n": Z, "values": [...]},
                ...
            },
            ...
        }
    """
    stats = {}
    
    for env_name, env_results in results.items():
        stats[env_name] = {}
        
        for config_id, rewards in env_results.items():
            if rewards:
                stats[env_name][config_id] = {
                    "mean": statistics.mean(rewards),
                    "std": statistics.stdev(rewards) if len(rewards) > 1 else 0,
                    "n": len(rewards),
                    "min": min(rewards),
                    "max": max(rewards),
                    "values": rewards,
                }
            else:
                stats[env_name][config_id] = {
                    "mean": None,
                    "std": None,
                    "n": 0,
                    "values": [],
                }
    
    return stats


def calculate_feature_contributions(stats: Dict) -> Dict:
    """
    Calculate feature contributions based on prop vs ablation.
    
    Contribution = prop_mean - ablation_mean
    Positive contribution means the feature helps.
    """
    contributions = {}
    
    ablation_tests = {
        "ab1": "Elitism",
        "ab2": "Aggressive Mutation",
        "ab3": "Video Analysis",
        "ab4": "Iteration Refinement",
    }
    
    for env_name, env_stats in stats.items():
        contributions[env_name] = {}
        
        prop_mean = env_stats.get("prop", {}).get("mean")
        prop_std = env_stats.get("prop", {}).get("std", 0)
        
        if prop_mean is None:
            continue
        
        for ablation_id, feature_name in ablation_tests.items():
            ablation_mean = env_stats.get(ablation_id, {}).get("mean")
            ablation_std = env_stats.get(ablation_id, {}).get("std", 0)
            
            if ablation_mean is not None:
                contribution = prop_mean - ablation_mean
                
                # Calculate percentage relative to prop
                if prop_mean != 0:
                    percentage = (contribution / abs(prop_mean)) * 100
                else:
                    percentage = 0
                
                contributions[env_name][feature_name] = {
                    "contribution": contribution,
                    "percentage": percentage,
                    "prop_mean": prop_mean,
                    "prop_std": prop_std,
                    "ablation_mean": ablation_mean,
                    "ablation_std": ablation_std,
                }
    
    return contributions


# ============================================================================
# CHARTS
# ============================================================================

def generate_comparison_chart(stats: Dict, ppo_stats: Dict, output_dir: Path) -> List[Tuple[str, str]]:
    """Generate comparison bar charts"""
    output_dir.mkdir(parents=True, exist_ok=True)
    charts = []
    
    for env_name, env_stats in stats.items():
        fig, ax = plt.subplots(figsize=(12, 6))
        
        configs = []
        means = []
        stds = []
        colors = []
        
        for config_id in CONFIG_ORDER:
            config_data = env_stats.get(config_id, {})
            if config_data.get("mean") is not None:
                configs.append(config_id)
                means.append(config_data["mean"])
                stds.append(config_data["std"] or 0)
                
                # Color coding
                if config_id == "full":
                    colors.append('#2ecc71')  # Green for full
                elif config_id == "prop":
                    colors.append('#3498db')  # Blue for prop
                elif config_id == "BL":
                    colors.append('#e74c3c')  # Red for baseline
                else:
                    colors.append('#95a5a6')  # Gray for others
        
        x = np.arange(len(configs))
        bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, alpha=0.8, edgecolor='black')
        
        # Add PPO baseline line
        if env_name in ppo_stats:
            ppo_mean = ppo_stats[env_name]["mean"]
            ppo_std = ppo_stats[env_name]["std"]
            ax.axhline(y=ppo_mean, color='purple', linestyle='--', linewidth=2, label=f'PPO ({ppo_mean:.2f} +/- {ppo_std:.2f})')
            ax.fill_between([-0.5, len(configs)-0.5], ppo_mean - ppo_std, ppo_mean + ppo_std, alpha=0.2, color='purple')
        
        ax.set_xlabel('Configuration', fontsize=12)
        ax.set_ylabel('Reward', fontsize=12)
        ax.set_title(f'{env_name} - ECPG vs PPO (10 runs)', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(configs, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
            ax.annotate(f'{mean:.1f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                       xytext=(0, 3), textcoords='offset points', ha='center', fontsize=8)
        
        plt.tight_layout()
        
        chart_path = output_dir / f'{env_name}_comparison.png'
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        charts.append((str(chart_path), f'{env_name} - Configuration Comparison'))
    
    return charts


def generate_feature_contribution_chart(contributions: Dict, output_dir: Path) -> List[Tuple[str, str]]:
    """Generate feature contribution charts"""
    charts = []
    
    for env_name, env_contrib in contributions.items():
        if not env_contrib:
            continue
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        features = list(env_contrib.keys())
        values = [env_contrib[f]["contribution"] for f in features]
        colors = ['#2ecc71' if v > 0 else '#e74c3c' for v in values]
        
        y = np.arange(len(features))
        bars = ax.barh(y, values, color=colors, alpha=0.8, edgecolor='black')
        
        ax.set_yticks(y)
        ax.set_yticklabels(features)
        ax.set_xlabel('Contribution (prop - ablation)', fontsize=12)
        ax.set_title(f'{env_name} - Feature Contributions', fontsize=14, fontweight='bold')
        ax.axvline(x=0, color='black', linewidth=1)
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for bar, val in zip(bars, values):
            x_pos = bar.get_width() + (5 if val >= 0 else -5)
            ax.annotate(f'{val:+.2f}', xy=(bar.get_width(), bar.get_y() + bar.get_height()/2),
                       xytext=(5 if val >= 0 else -5, 0), textcoords='offset points',
                       ha='left' if val >= 0 else 'right', va='center', fontsize=10)
        
        plt.tight_layout()
        
        chart_path = output_dir / f'{env_name}_contributions.png'
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        charts.append((str(chart_path), f'{env_name} - Feature Contributions'))
    
    return charts


# ============================================================================
# WORD DOCUMENT GENERATION
# ============================================================================

def set_cell_shading(cell, color):
    """Set cell background color"""
    shading_elm = OxmlElement('w:shd')
    shading_elm.set(qn('w:fill'), color)
    cell._tc.get_or_add_tcPr().append(shading_elm)


def create_word_document(stats: Dict, ppo_stats: Dict, contributions: Dict, 
                         charts: List[Tuple[str, str]], output_dir: Path) -> Path:
    """Create comprehensive Word document"""
    doc = Document()
    
    # Title
    title = doc.add_heading('ECPG Ablation Study Report', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.add_run('Aggregated Results from 10 Independent Runs\n').bold = True
    subtitle.add_run(f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    
    doc.add_paragraph()
    
    # Executive Summary
    doc.add_heading('Executive Summary', 1)
    
    summary = doc.add_paragraph()
    summary.add_run('This report presents the aggregated results of the ECPG ablation study, ')
    summary.add_run('comparing performance across 10 independent runs for each configuration. ')
    summary.add_run('Results are compared against the PPO baseline (also 10 runs).')
    
    doc.add_paragraph()
    
    # Methodology
    doc.add_heading('Methodology', 1)
    
    method = doc.add_paragraph()
    method.add_run('Experimental Setup:\n').bold = True
    method.add_run('- Generations: 20\n')
    method.add_run('- Population size: 18\n')
    method.add_run('- Evaluation episodes: 21 (median-based)\n')
    method.add_run('- MAX_ITERATIONS: 2 (for applicable configs)\n')
    method.add_run('- Independent runs: 10\n')
    method.add_run('- LLM: Qwen3-Coder 30B (code) + Qwen3-VL 8B (video)\n')
    
    doc.add_paragraph()
    
    # Feature Matrix
    doc.add_heading('Feature Configuration Matrix', 1)
    
    matrix_table = doc.add_table(rows=len(FEATURE_MATRIX) + 1, cols=len(CONFIG_ORDER) + 1)
    matrix_table.style = 'Table Grid'
    
    # Header row
    header_row = matrix_table.rows[0]
    header_row.cells[0].text = 'Feature'
    set_cell_shading(header_row.cells[0], 'D9E2F3')
    for i, config_id in enumerate(CONFIG_ORDER):
        header_row.cells[i + 1].text = config_id
        set_cell_shading(header_row.cells[i + 1], 'D9E2F3')
        header_row.cells[i + 1].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    # Data rows
    for row_idx, (feature_name, feature_values) in enumerate(FEATURE_MATRIX.items()):
        row = matrix_table.rows[row_idx + 1]
        row.cells[0].text = feature_name
        
        for col_idx, config_id in enumerate(CONFIG_ORDER):
            value = feature_values[config_id]
            row.cells[col_idx + 1].text = str(value)
            row.cells[col_idx + 1].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            
            if value == 0:
                set_cell_shading(row.cells[col_idx + 1], 'FFCCCC')  # Red for disabled
            elif value == 1:
                set_cell_shading(row.cells[col_idx + 1], 'CCFFCC')  # Green for enabled
            elif value == 2:
                set_cell_shading(row.cells[col_idx + 1], 'CCFFCC')  # Green for 2 iterations
    
    doc.add_paragraph()
    doc.add_page_break()
    
    # Results per Environment
    doc.add_heading('Results by Environment', 1)
    
    for env_name, env_stats in stats.items():
        doc.add_heading(env_name, 2)
        
        # PPO comparison info
        if env_name in ppo_stats:
            ppo_info = doc.add_paragraph()
            ppo_info.add_run('PPO Baseline (10 runs): ').bold = True
            ppo_info.add_run(f'{ppo_stats[env_name]["mean"]:.2f} +/- {ppo_stats[env_name]["std"]:.2f}')
        
        doc.add_paragraph()
        
        # Results table
        doc.add_heading('Configuration Results', 3)
        
        results_table = doc.add_table(rows=len(CONFIG_ORDER) + 1, cols=6)
        results_table.style = 'Table Grid'
        
        # Header
        headers = ['Config', 'Mean', 'Std', 'N', 'Min', 'Max']
        header_row = results_table.rows[0]
        for i, header in enumerate(headers):
            header_row.cells[i].text = header
            set_cell_shading(header_row.cells[i], 'D9E2F3')
            header_row.cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        
        # Data
        for row_idx, config_id in enumerate(CONFIG_ORDER):
            row = results_table.rows[row_idx + 1]
            config_data = env_stats.get(config_id, {})
            
            row.cells[0].text = config_id
            row.cells[0].paragraphs[0].runs[0].bold = True
            
            if config_data.get("mean") is not None:
                row.cells[1].text = f'{config_data["mean"]:.2f}'
                row.cells[2].text = f'{config_data["std"]:.2f}'
                row.cells[3].text = str(config_data["n"])
                row.cells[4].text = f'{config_data["min"]:.2f}'
                row.cells[5].text = f'{config_data["max"]:.2f}'
            else:
                for i in range(1, 6):
                    row.cells[i].text = 'N/A'
            
            for i in range(1, 6):
                row.cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        
        doc.add_paragraph()
        
        # Feature Contributions
        env_contrib = contributions.get(env_name, {})
        if env_contrib:
            doc.add_heading('Feature Contributions', 3)
            
            contrib_table = doc.add_table(rows=len(env_contrib) + 1, cols=4)
            contrib_table.style = 'Table Grid'
            
            # Header
            headers = ['Feature', 'Contribution', 'Percentage', 'Impact']
            header_row = contrib_table.rows[0]
            for i, header in enumerate(headers):
                header_row.cells[i].text = header
                set_cell_shading(header_row.cells[i], 'D9E2F3')
                header_row.cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            
            # Sort by contribution
            sorted_contrib = sorted(env_contrib.items(), key=lambda x: x[1]["contribution"], reverse=True)
            
            for row_idx, (feature_name, contrib_data) in enumerate(sorted_contrib):
                row = contrib_table.rows[row_idx + 1]
                
                row.cells[0].text = feature_name
                row.cells[1].text = f'{contrib_data["contribution"]:+.2f}'
                row.cells[2].text = f'{contrib_data["percentage"]:+.1f}%'
                
                if contrib_data["contribution"] > 0:
                    row.cells[3].text = 'POSITIVE'
                    set_cell_shading(row.cells[3], 'CCFFCC')
                else:
                    row.cells[3].text = 'NEGATIVE'
                    set_cell_shading(row.cells[3], 'FFCCCC')
                
                for i in range(1, 4):
                    row.cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        
        doc.add_paragraph()
    
    doc.add_page_break()
    
    # Visual Analysis
    doc.add_heading('Visual Analysis', 1)
    
    for chart_path, chart_title in charts:
        doc.add_heading(chart_title, 2)
        if Path(chart_path).exists():
            doc.add_picture(chart_path, width=Inches(6))
        doc.add_paragraph()
    
    doc.add_page_break()
    
    # ECPG vs PPO Summary
    doc.add_heading('ECPG vs PPO Comparison', 1)
    
    comparison_table = doc.add_table(rows=len(ENVIRONMENTS) + 1, cols=5)
    comparison_table.style = 'Table Grid'
    
    # Header
    headers = ['Environment', 'ECPG Best (Mean +/- Std)', 'PPO (Mean +/- Std)', 'Difference', 'Winner']
    header_row = comparison_table.rows[0]
    for i, header in enumerate(headers):
        header_row.cells[i].text = header
        set_cell_shading(header_row.cells[i], 'D9E2F3')
        header_row.cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    for row_idx, env_name in enumerate(ENVIRONMENTS):
        row = comparison_table.rows[row_idx + 1]
        row.cells[0].text = env_name
        
        # Find best ECPG config
        env_stats = stats.get(env_name, {})
        best_config = None
        best_mean = None
        
        for config_id, config_data in env_stats.items():
            if config_data.get("mean") is not None:
                if best_mean is None or config_data["mean"] > best_mean:
                    best_mean = config_data["mean"]
                    best_config = config_id
        
        if best_config:
            best_data = env_stats[best_config]
            row.cells[1].text = f'{best_config}: {best_data["mean"]:.2f} +/- {best_data["std"]:.2f}'
        else:
            row.cells[1].text = 'N/A'
        
        # PPO
        if env_name in ppo_stats:
            ppo_mean = ppo_stats[env_name]["mean"]
            ppo_std = ppo_stats[env_name]["std"]
            row.cells[2].text = f'{ppo_mean:.2f} +/- {ppo_std:.2f}'
            
            if best_mean is not None:
                diff = best_mean - ppo_mean
                row.cells[3].text = f'{diff:+.2f}'
                
                if diff > 0:
                    row.cells[4].text = 'ECPG'
                    set_cell_shading(row.cells[4], 'CCFFCC')
                else:
                    row.cells[4].text = 'PPO'
                    set_cell_shading(row.cells[4], 'FFCCCC')
        else:
            row.cells[2].text = 'N/A'
            row.cells[3].text = 'N/A'
            row.cells[4].text = 'N/A'
        
        for i in range(1, 5):
            row.cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    doc.add_paragraph()
    
    # Conclusions
    doc.add_heading('Conclusions', 1)
    
    conclusions = doc.add_paragraph()
    conclusions.add_run('Key Findings:\n\n').bold = True
    
    # Aggregate feature contributions
    feature_totals = {}
    for env_name, env_contrib in contributions.items():
        for feature_name, contrib_data in env_contrib.items():
            if feature_name not in feature_totals:
                feature_totals[feature_name] = []
            feature_totals[feature_name].append(contrib_data["contribution"])
    
    feature_avg = {f: np.mean(v) for f, v in feature_totals.items()}
    sorted_features = sorted(feature_avg.items(), key=lambda x: x[1], reverse=True)
    
    for i, (feature_name, avg_contrib) in enumerate(sorted_features, 1):
        conclusions.add_run(f'{i}. {feature_name}: ').bold = True
        conclusions.add_run(f'Average contribution of {avg_contrib:+.2f}. ')
        if avg_contrib > 0:
            conclusions.add_run('Recommended to enable.\n')
        else:
            conclusions.add_run('Consider reviewing implementation.\n')
    
    # Footer
    doc.add_paragraph()
    footer = doc.add_paragraph()
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run('Generated by ECPG Ablation Study Report Generator\n').italic = True
    footer.add_run(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n').italic = True
    footer.add_run('LLM System: Qwen3-VL 8B + Qwen3-Coder 30B (Local)').italic = True
    
    # Save
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'ECPG_10Runs_Report_{timestamp}.docx'
    filepath = output_dir / filename
    
    doc.save(filepath)
    
    return filepath


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='ECPG Ablation Study - 10 Runs Aggregated Report Generator'
    )
    
    parser.add_argument('--input', type=str, default='ablation_studies',
                        help='Input directory with run_01, run_02, ... folders')
    parser.add_argument('--ppo-input', type=str, default='ppo_baselines',
                        help='PPO baselines directory')
    parser.add_argument('--output', type=str, default='reports',
                        help='Output directory')
    parser.add_argument('--n-runs', type=int, default=10,
                        help='Number of runs to aggregate')
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("  ECPG ABLATION STUDY - 10 RUNS AGGREGATED REPORT")
    print("="*70)
    
    input_dir = Path(args.input)
    ppo_dir = Path(args.ppo_input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load ECPG results
    print(f"\nLoading ECPG results from {input_dir}...")
    results = load_all_runs(input_dir, args.n_runs)
    
    # Check if we have data
    total_experiments = sum(len(v) for env in results.values() for v in env.values())
    if total_experiments == 0:
        print("\nNo results found!")
        return
    
    print(f"\nTotal experiments loaded: {total_experiments}")
    
    # Load PPO results
    print(f"\nLoading PPO results from {ppo_dir}...")
    ppo_stats = load_ppo_results(ppo_dir)
    
    for env_name, ppo_data in ppo_stats.items():
        print(f"  {env_name}: {ppo_data['mean']:.2f} +/- {ppo_data['std']:.2f} ({ppo_data['n_runs']} runs)")
    
    # Calculate statistics
    print("\nCalculating statistics...")
    stats = calculate_aggregated_stats(results)
    contributions = calculate_feature_contributions(stats)
    
    # Generate charts
    print("\nGenerating charts...")
    charts_dir = output_dir / 'ablation_charts_10runs'
    charts = generate_comparison_chart(stats, ppo_stats, charts_dir)
    charts.extend(generate_feature_contribution_chart(contributions, charts_dir))
    print(f"  Generated {len(charts)} charts")
    
    # Generate Word document
    print("\nCreating Word document...")
    filepath = create_word_document(stats, ppo_stats, contributions, charts, output_dir)
    print(f"  Document saved: {filepath}")
    
    # Print summary
    print("\n" + "="*70)
    print("  SUMMARY")
    print("="*70)
    
    for env_name, env_stats in stats.items():
        print(f"\n{env_name}:")
        
        # PPO
        if env_name in ppo_stats:
            print(f"  PPO: {ppo_stats[env_name]['mean']:.2f} +/- {ppo_stats[env_name]['std']:.2f}")
        
        # Best ECPG config
        best_config = None
        best_mean = None
        for config_id, config_data in env_stats.items():
            if config_data.get("mean") is not None:
                if best_mean is None or config_data["mean"] > best_mean:
                    best_mean = config_data["mean"]
                    best_config = config_id
        
        if best_config:
            best_data = env_stats[best_config]
            print(f"  ECPG Best: {best_config} = {best_data['mean']:.2f} +/- {best_data['std']:.2f} ({best_data['n']} runs)")
        
        # Feature contributions
        env_contrib = contributions.get(env_name, {})
        if env_contrib:
            print("  Feature Contributions:")
            for f, c in sorted(env_contrib.items(), key=lambda x: x[1]["contribution"], reverse=True):
                print(f"    {f}: {c['contribution']:+.2f}")
    
    print("\n" + "="*70)
    print(f"  Report: {filepath}")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
