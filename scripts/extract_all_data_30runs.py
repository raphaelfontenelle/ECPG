#!/usr/bin/env python3
"""
ECPG - Data Extraction and Analysis (30 runs)
==============================================

Extracts all experimental data and generates:
- Ablation study tables (10 configs × 2 envs × 30 runs)
- Extended evaluation tables (2 configs × 3 envs × 30 runs)
- PPO baseline tables (5 envs × 30 runs)
- Cohen's d effect size comparisons
- CI 95% with t-distribution

Metric: best_reward_ever (median of 21 episodes)

Usage:
    python extract_all_data_30runs.py
    python extract_all_data_30runs.py --output results_30runs.md
"""

import json
import glob
import os
import argparse
import numpy as np
from pathlib import Path
from scipy import stats


# =============================================================================
# CONFIGURATION
# =============================================================================

ABLATION_CONFIGS = ["BL", "BL2", "prop", "ab1", "ab2", "ab3", "ab4", "pod_rep", "metrics", "full"]
ABLATION_ENVS = ["LunarLander-v3", "Reacher-v5"]
ABLATION_TARGET_GEN = 19  # 20 generations (0-indexed)

EXTENDED_CONFIGS = ["prop", "pod_rep"]
EXTENDED_ENVS = ["Swimmer-v5", "Pendulum-v1", "HalfCheetah-v5"]
EXTENDED_TARGET_GEN = 29  # 30 generations (0-indexed)

PPO_ENVS = ["LunarLander-v3", "Reacher-v5", "Swimmer-v5", "Pendulum-v1", "HalfCheetah-v5"]

N_RUNS = 30  # Target number of runs


# =============================================================================
# DATA EXTRACTION FUNCTIONS
# =============================================================================

def extract_ablation_data(outputs_dir="outputs"):
    """Extract best_reward_ever from ablation study experiments"""
    data = {}
    
    for env in ABLATION_ENVS:
        data[env] = {}
        for config in ABLATION_CONFIGS:
            pattern = f"{outputs_dir}/{env}_{config}_*/checkpoints/experiment_state.json"
            files = sorted(glob.glob(pattern))
            
            rewards = []
            for f in files:
                try:
                    with open(f) as fp:
                        d = json.load(fp)
                    gen = d.get("generation", -1)
                    if gen >= ABLATION_TARGET_GEN:
                        reward = d.get("best_reward_ever")
                        if reward is not None and np.isfinite(reward):
                            rewards.append(float(reward))
                except Exception:
                    continue
            
            # Take first N_RUNS if we have more
            rewards = rewards[:N_RUNS]
            data[env][config] = rewards
            
            if len(rewards) < N_RUNS:
                print(f"  WARNING: {env} {config} has only {len(rewards)}/{N_RUNS} valid runs (filtered -inf)")
    
    return data


def extract_extended_data(outputs_dir="outputs"):
    """Extract best_reward_ever from extended evaluation experiments"""
    data = {}
    
    for env in EXTENDED_ENVS:
        data[env] = {}
        for config in EXTENDED_CONFIGS:
            # Match both naming patterns
            pattern1 = f"{outputs_dir}/{env}_{config}_30gen_run*_*/checkpoints/experiment_state.json"
            files = sorted(glob.glob(pattern1))
            
            rewards = []
            for f in files:
                try:
                    with open(f) as fp:
                        d = json.load(fp)
                    gen = d.get("generation", -1)
                    if gen >= EXTENDED_TARGET_GEN:
                        reward = d.get("best_reward_ever")
                        if reward is not None and np.isfinite(reward):
                            rewards.append(float(reward))
                except Exception:
                    continue
            
            # Take first N_RUNS if we have more
            rewards = rewards[:N_RUNS]
            data[env][config] = rewards
            
            if len(rewards) < N_RUNS:
                print(f"  WARNING: {env} {config} has only {len(rewards)}/{N_RUNS} valid runs")
    
    return data


def extract_ppo_data(ppo_dir="ppo_baselines"):
    """Extract median_reward from PPO baseline runs"""
    data = {}
    
    for env in PPO_ENVS:
        rewards = []
        for run_id in range(1, N_RUNS + 1):
            metrics_path = f"{ppo_dir}/{env}/run_{run_id:02d}/metrics.json"
            try:
                with open(metrics_path) as f:
                    d = json.load(f)
                median_reward = d.get("median_reward")
                if median_reward is not None:
                    rewards.append(float(median_reward))
            except Exception:
                continue
        
        data[env] = rewards
        
        if len(rewards) < N_RUNS:
            print(f"  WARNING: PPO {env} has only {len(rewards)}/{N_RUNS} runs")
    
    return data


# =============================================================================
# STATISTICAL FUNCTIONS
# =============================================================================

def compute_stats(rewards):
    """Compute mean, std, CI 95%, min, max for a list of rewards"""
    if not rewards:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), 
                "ci95": float("nan"), "min": float("nan"), "max": float("nan")}
    
    n = len(rewards)
    arr = np.array(rewards)
    mean = np.mean(arr)
    std = np.std(arr, ddof=1)  # Bessel's correction
    
    if n > 1:
        t_critical = stats.t.ppf(0.975, df=n-1)
        ci95 = t_critical * std / np.sqrt(n)
    else:
        ci95 = float("nan")
    
    return {
        "n": n,
        "mean": float(mean),
        "std": float(std),
        "ci95": float(ci95),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "values": rewards,
    }


def cohens_d(group1, group2):
    """Compute Cohen's d effect size between two groups"""
    if len(group1) < 2 or len(group2) < 2:
        return float("nan")
    
    n1, n2 = len(group1), len(group2)
    mean1, mean2 = np.mean(group1), np.mean(group2)
    var1 = np.var(group1, ddof=1)
    var2 = np.var(group2, ddof=1)
    
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    if pooled_std == 0:
        return float("nan")
    
    return float((mean1 - mean2) / pooled_std)


def interpret_cohens_d(d):
    """Interpret Cohen's d magnitude"""
    if np.isnan(d):
        return "N/A"
    d_abs = abs(d)
    if d_abs < 0.2:
        return "negligible"
    elif d_abs < 0.5:
        return "small"
    elif d_abs < 0.8:
        return "medium"
    else:
        return "large"


# =============================================================================
# REPORT GENERATION
# =============================================================================

def generate_report(ablation_data, extended_data, ppo_data, output_file="results_30runs.md"):
    """Generate comprehensive markdown report"""
    
    lines = []
    lines.append("# ECPG - Experimental Results (30 Runs)")
    lines.append("")
    lines.append(f"**Generated:** {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("**Methodology:**")
    lines.append(f"- {N_RUNS} independent runs per configuration")
    lines.append("- Metric: `best_reward_ever` (median of 21 evaluation episodes)")
    lines.append("- CI 95% using Student's t-distribution with n-1 degrees of freedom")
    lines.append("- Cohen's d for effect size comparison")
    lines.append("")
    
    # =========================================================================
    # PPO BASELINES
    # =========================================================================
    lines.append("---")
    lines.append("")
    lines.append("## 1. PPO Baselines (30 runs)")
    lines.append("")
    lines.append("| Environment | N | Mean | Std | CI 95% | Min | Max |")
    lines.append("|-------------|--:|-----:|----:|-------:|----:|----:|")
    
    ppo_stats = {}
    for env in PPO_ENVS:
        s = compute_stats(ppo_data.get(env, []))
        ppo_stats[env] = s
        lines.append(f"| {env} | {s['n']} | {s['mean']:.2f} | {s['std']:.2f} | "
                     f"±{s['ci95']:.2f} | {s['min']:.2f} | {s['max']:.2f} |")
    
    lines.append("")
    
    # =========================================================================
    # ABLATION STUDY
    # =========================================================================
    lines.append("---")
    lines.append("")
    lines.append("## 2. Ablation Study (30 runs, 20 generations)")
    lines.append("")
    
    ablation_stats = {}
    
    for env in ABLATION_ENVS:
        ablation_stats[env] = {}
        lines.append(f"### {env}")
        lines.append("")
        
        # PPO reference
        ppo_s = ppo_stats.get(env, {})
        lines.append(f"**PPO Baseline:** {ppo_s.get('mean', 'N/A'):.2f} ± {ppo_s.get('std', 'N/A'):.2f} "
                     f"(CI: ±{ppo_s.get('ci95', 'N/A'):.2f})")
        lines.append("")
        
        # Main table
        lines.append("| Config | N | Mean | Std | CI 95% | Min | Max |")
        lines.append("|--------|--:|-----:|----:|-------:|----:|----:|")
        
        for config in ABLATION_CONFIGS:
            rewards = ablation_data.get(env, {}).get(config, [])
            s = compute_stats(rewards)
            ablation_stats[env][config] = s
            lines.append(f"| {config} | {s['n']} | {s['mean']:.2f} | {s['std']:.2f} | "
                         f"±{s['ci95']:.2f} | {s['min']:.2f} | {s['max']:.2f} |")
        
        lines.append("")
        
        # Individual values table
        lines.append(f"#### {env} — Individual Values (best_reward_ever)")
        lines.append("")
        
        # Header
        header = "| Config |"
        separator = "|--------|"
        for i in range(1, N_RUNS + 1):
            header += f" Run {i:02d} |"
            separator += "-------:|"
        lines.append(header)
        lines.append(separator)
        
        for config in ABLATION_CONFIGS:
            s = ablation_stats[env][config]
            values = s.get("values", [])
            row = f"| {config} |"
            for i in range(N_RUNS):
                if i < len(values):
                    row += f" {values[i]:.2f} |"
                else:
                    row += " — |"
            lines.append(row)
        
        lines.append("")
    
    # =========================================================================
    # ABLATION: COHEN'S D (each config vs prop)
    # =========================================================================
    lines.append("### Cohen's d — Effect Size (each config vs prop)")
    lines.append("")
    lines.append("Positive d = config better than prop; Negative d = config worse than prop")
    lines.append("")
    lines.append("| Config | LunarLander-v3 d | Interpretation | Reacher-v5 d | Interpretation |")
    lines.append("|--------|----------------:|----------------|-------------:|----------------|")
    
    for config in ABLATION_CONFIGS:
        if config == "prop":
            lines.append(f"| {config} | — | reference | — | reference |")
            continue
        
        ll_prop = ablation_stats.get("LunarLander-v3", {}).get("prop", {}).get("values", [])
        ll_config = ablation_stats.get("LunarLander-v3", {}).get(config, {}).get("values", [])
        d_ll = cohens_d(ll_config, ll_prop)
        
        re_prop = ablation_stats.get("Reacher-v5", {}).get("prop", {}).get("values", [])
        re_config = ablation_stats.get("Reacher-v5", {}).get(config, {}).get("values", [])
        d_re = cohens_d(re_config, re_prop)
        
        lines.append(f"| {config} | {d_ll:.3f} | {interpret_cohens_d(d_ll)} | "
                     f"{d_re:.3f} | {interpret_cohens_d(d_re)} |")
    
    lines.append("")
    
    # =========================================================================
    # ABLATION: FEATURE CONTRIBUTION (prop - ablation)
    # =========================================================================
    lines.append("### Feature Contribution Analysis")
    lines.append("")
    lines.append("Contribution = prop mean - ablation mean (positive = feature helps)")
    lines.append("")
    lines.append("| Feature Removed | Config | LL Contribution | LL Cohen's d | Re Contribution | Re Cohen's d |")
    lines.append("|-----------------|--------|----------------:|-------------:|----------------:|-------------:|")
    
    feature_map = [
        ("Elitism", "ab1"),
        ("Aggr. Mutation", "ab2"),
        ("Video Analysis", "ab3"),
        ("Iterations (MAX_ITER)", "ab4"),
    ]
    
    for feature_name, config in feature_map:
        ll_prop_s = ablation_stats.get("LunarLander-v3", {}).get("prop", {})
        ll_abl_s = ablation_stats.get("LunarLander-v3", {}).get(config, {})
        re_prop_s = ablation_stats.get("Reacher-v5", {}).get("prop", {})
        re_abl_s = ablation_stats.get("Reacher-v5", {}).get(config, {})
        
        ll_contrib = ll_prop_s.get("mean", 0) - ll_abl_s.get("mean", 0)
        re_contrib = re_prop_s.get("mean", 0) - re_abl_s.get("mean", 0)
        
        d_ll = cohens_d(ll_prop_s.get("values", []), ll_abl_s.get("values", []))
        d_re = cohens_d(re_prop_s.get("values", []), re_abl_s.get("values", []))
        
        lines.append(f"| {feature_name} | {config} | {ll_contrib:+.2f} | "
                     f"{d_ll:.3f} ({interpret_cohens_d(d_ll)}) | "
                     f"{re_contrib:+.2f} | {d_re:.3f} ({interpret_cohens_d(d_re)}) |")
    
    # Iterations: BL vs BL2
    ll_bl = ablation_stats.get("LunarLander-v3", {}).get("BL", {})
    ll_bl2 = ablation_stats.get("LunarLander-v3", {}).get("BL2", {})
    re_bl = ablation_stats.get("Reacher-v5", {}).get("BL", {})
    re_bl2 = ablation_stats.get("Reacher-v5", {}).get("BL2", {})
    
    ll_iter_contrib = ll_bl2.get("mean", 0) - ll_bl.get("mean", 0)
    re_iter_contrib = re_bl2.get("mean", 0) - re_bl.get("mean", 0)
    d_ll_iter = cohens_d(ll_bl2.get("values", []), ll_bl.get("values", []))
    d_re_iter = cohens_d(re_bl2.get("values", []), re_bl.get("values", []))
    
    lines.append(f"| Iterations (BL→BL2) | BL vs BL2 | {ll_iter_contrib:+.2f} | "
                 f"{d_ll_iter:.3f} ({interpret_cohens_d(d_ll_iter)}) | "
                 f"{re_iter_contrib:+.2f} | {d_re_iter:.3f} ({interpret_cohens_d(d_re_iter)}) |")
    
    lines.append("")
    
    # =========================================================================
    # EXTENDED EVALUATION
    # =========================================================================
    lines.append("---")
    lines.append("")
    lines.append("## 3. Extended Evaluation (30 runs, 30 generations)")
    lines.append("")
    
    extended_stats = {}
    
    lines.append("| Environment | Config | N | Mean | Std | CI 95% | Min | Max |")
    lines.append("|-------------|--------|--:|-----:|----:|-------:|----:|----:|")
    
    for env in EXTENDED_ENVS:
        extended_stats[env] = {}
        for config in EXTENDED_CONFIGS:
            rewards = extended_data.get(env, {}).get(config, [])
            s = compute_stats(rewards)
            extended_stats[env][config] = s
            lines.append(f"| {env} | {config} | {s['n']} | {s['mean']:.2f} | {s['std']:.2f} | "
                         f"±{s['ci95']:.2f} | {s['min']:.2f} | {s['max']:.2f} |")
    
    lines.append("")
    
    # =========================================================================
    # EXTENDED: ECPG vs PPO
    # =========================================================================
    lines.append("### ECPG vs PPO Comparison (Extended Evaluation)")
    lines.append("")
    lines.append("| Environment | Config | ECPG Mean ± CI | PPO Mean ± CI | Delta (%) | Cohen's d | Interpretation |")
    lines.append("|-------------|--------|---------------:|-------------:|----------:|----------:|----------------|")
    
    for env in EXTENDED_ENVS:
        ppo_s = ppo_stats.get(env, {})
        ppo_vals = ppo_data.get(env, [])
        
        for config in EXTENDED_CONFIGS:
            ecpg_s = extended_stats.get(env, {}).get(config, {})
            ecpg_vals = ecpg_s.get("values", [])
            
            if ppo_s.get("mean", 0) != 0:
                delta_pct = ((ecpg_s.get("mean", 0) - ppo_s.get("mean", 0)) / abs(ppo_s.get("mean", 0))) * 100
            else:
                delta_pct = float("nan")
            
            d = cohens_d(ecpg_vals, ppo_vals)
            
            lines.append(f"| {env} | {config} | {ecpg_s.get('mean', 0):.2f} ± {ecpg_s.get('ci95', 0):.2f} | "
                         f"{ppo_s.get('mean', 0):.2f} ± {ppo_s.get('ci95', 0):.2f} | "
                         f"{delta_pct:+.1f}% | {d:.3f} | {interpret_cohens_d(d)} |")
    
    lines.append("")
    
    # =========================================================================
    # EXTENDED: prop vs pod_rep (Cohen's d)
    # =========================================================================
    lines.append("### prop vs pod_rep Comparison")
    lines.append("")
    lines.append("| Environment | prop Mean ± CI | pod_rep Mean ± CI | Cohen's d | Interpretation |")
    lines.append("|-------------|---------------:|------------------:|----------:|----------------|")
    
    for env in EXTENDED_ENVS:
        prop_s = extended_stats.get(env, {}).get("prop", {})
        podrep_s = extended_stats.get(env, {}).get("pod_rep", {})
        
        d = cohens_d(
            podrep_s.get("values", []),
            prop_s.get("values", [])
        )
        
        lines.append(f"| {env} | {prop_s.get('mean', 0):.2f} ± {prop_s.get('ci95', 0):.2f} | "
                     f"{podrep_s.get('mean', 0):.2f} ± {podrep_s.get('ci95', 0):.2f} | "
                     f"{d:.3f} | {interpret_cohens_d(d)} |")
    
    lines.append("")
    
    # =========================================================================
    # BEST INDIVIDUAL POLICIES
    # =========================================================================
    lines.append("---")
    lines.append("")
    lines.append("## 4. Best Individual Policies")
    lines.append("")
    lines.append("| Environment | Config | Best Reward (median) | PPO Mean | Delta (%) |")
    lines.append("|-------------|--------|---------------------:|---------:|----------:|")
    
    # Combine ablation and extended data
    all_data = {}
    for env in ABLATION_ENVS:
        all_data[env] = {}
        for config in ABLATION_CONFIGS:
            all_data[env][config] = ablation_data.get(env, {}).get(config, [])
    
    for env in EXTENDED_ENVS:
        if env not in all_data:
            all_data[env] = {}
        for config in EXTENDED_CONFIGS:
            all_data[env][config] = extended_data.get(env, {}).get(config, [])
    
    for env in PPO_ENVS:
        best_reward = -float("inf")
        best_config = ""
        
        for config, rewards in all_data.get(env, {}).items():
            if rewards:
                max_r = max(rewards)
                if max_r > best_reward:
                    best_reward = max_r
                    best_config = config
        
        ppo_mean = ppo_stats.get(env, {}).get("mean", 0)
        if ppo_mean != 0:
            delta_pct = ((best_reward - ppo_mean) / abs(ppo_mean)) * 100
        else:
            delta_pct = float("nan")
        
        result = "ECPG" if best_reward > ppo_mean else "PPO"
        lines.append(f"| {env} | {best_config} | {best_reward:.2f} | "
                     f"{ppo_mean:.2f} | {delta_pct:+.1f}% ({result}) |")
    
    lines.append("")
    
    # =========================================================================
    # SAVE REPORT
    # =========================================================================
    
    lines.append("---")
    lines.append("")
    lines.append("## Configuration Reference")
    lines.append("")
    lines.append("### Ablation Matrix")
    lines.append("")
    lines.append("| Feature | BL | BL2 | prop | ab1 | ab2 | ab3 | ab4 | pod_rep | metrics | full |")
    lines.append("|---------|:--:|:---:|:----:|:---:|:---:|:---:|:---:|:-------:|:-------:|:----:|")
    lines.append("| Demo Video | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 1 |")
    lines.append("| Elitism | 0 | 0 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 |")
    lines.append("| Aggr. Mutation | 0 | 0 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 |")
    lines.append("| Task Metrics | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |")
    lines.append("| Video Analysis | 0 | 0 | 1 | 1 | 1 | 0 | 1 | 1 | 1 | 1 |")
    lines.append("| MAX_ITERATIONS | 0 | 2 | 2 | 2 | 2 | 2 | 0 | 2 | 2 | 2 |")
    lines.append("")
    lines.append("### Extended Evaluation Parameters")
    lines.append("")
    lines.append("| Parameter | Ablation Study | Extended Evaluation |")
    lines.append("|-----------|---------------|---------------------|")
    lines.append("| Generations | 20 | 30 |")
    lines.append("| Population size | 18 | 21 |")
    lines.append("| MAX_ITERATIONS | 2 | 3 |")
    lines.append("| Evaluation episodes | 21 (median) | 21 (median) |")
    lines.append("| Independent runs | 30 | 30 |")
    lines.append("")
    lines.append(f"*Data extracted from experiment_state.json using best_reward_ever (median of 21 episodes)*")
    
    # Write report
    report_text = "\n".join(lines)
    
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(report_text)
    
    print(f"\nReport saved to: {output_file}")
    
    # Also save raw data as JSON for later use
    json_file = output_file.replace(".md", ".json")
    raw_data = {
        "ablation": {env: {config: ablation_stats[env][config] 
                          for config in ABLATION_CONFIGS} 
                    for env in ABLATION_ENVS},
        "extended": {env: {config: extended_stats[env][config]
                          for config in EXTENDED_CONFIGS}
                    for env in EXTENDED_ENVS},
        "ppo": {env: ppo_stats[env] for env in PPO_ENVS},
    }
    
    # Remove numpy arrays for JSON serialization
    def clean_for_json(obj):
        if isinstance(obj, dict):
            return {k: clean_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [clean_for_json(v) for v in obj]
        elif isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj
    
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(clean_for_json(raw_data), f, indent=2)
    
    print(f"Raw data saved to: {json_file}")
    
    return report_text


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="ECPG Data Extraction (30 runs)")
    parser.add_argument("--output", type=str, default="data/results_30runs.md",
                       help="Output markdown file (also writes the sibling .json)")
    parser.add_argument("--outputs-dir", type=str, default="outputs",
                       help="Directory with experiment outputs")
    parser.add_argument("--ppo-dir", type=str, default="ppo_baselines",
                       help="Directory with PPO baselines")
    args = parser.parse_args()
    
    print("=" * 70)
    print("ECPG - DATA EXTRACTION AND ANALYSIS (30 RUNS)")
    print("=" * 70)
    
    # Extract data
    print("\n[1/3] Extracting ablation study data...")
    ablation_data = extract_ablation_data(args.outputs_dir)
    
    print("\n[2/3] Extracting extended evaluation data...")
    extended_data = extract_extended_data(args.outputs_dir)
    
    print("\n[3/3] Extracting PPO baseline data...")
    ppo_data = extract_ppo_data(args.ppo_dir)
    
    # Summary
    print("\n" + "=" * 70)
    print("DATA SUMMARY")
    print("=" * 70)
    
    print("\nAblation Study:")
    for env in ABLATION_ENVS:
        for config in ABLATION_CONFIGS:
            n = len(ablation_data.get(env, {}).get(config, []))
            status = "OK" if n >= N_RUNS else f"INCOMPLETE ({n})"
            print(f"  {env:20s} {config:10s}: {n:3d} runs  [{status}]")
    
    print("\nExtended Evaluation:")
    for env in EXTENDED_ENVS:
        for config in EXTENDED_CONFIGS:
            n = len(extended_data.get(env, {}).get(config, []))
            status = "OK" if n >= N_RUNS else f"INCOMPLETE ({n})"
            print(f"  {env:20s} {config:10s}: {n:3d} runs  [{status}]")
    
    print("\nPPO Baselines:")
    for env in PPO_ENVS:
        n = len(ppo_data.get(env, []))
        status = "OK" if n >= N_RUNS else f"INCOMPLETE ({n})"
        print(f"  {env:20s}: {n:3d} runs  [{status}]")
    
    # Generate report
    print("\n" + "=" * 70)
    print("GENERATING REPORT")
    print("=" * 70)
    
    generate_report(ablation_data, extended_data, ppo_data, args.output)
    
    print("\n" + "=" * 70)
    print("DONE!")
    print("=" * 70)


if __name__ == "__main__":
    main()
