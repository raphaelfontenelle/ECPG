"""
Report Generator - Creates reports and visualizations
FIXED VERSION with correct imports and heatmap labels
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List
import config
from scipy.stats import ttest_ind  # CORRIGIDO: import direto
from best_policy_video_recorder import BestPolicyVideoRecorder


class ReportGenerator:
    def __init__(self, run_name: str, env_name: str = None):
        """
        Initialize report generator
        
        Args:
            run_name: Name of the run
            env_name: Environment name (for video recording)
        """
        self.run_name = run_name
        self.env_name = env_name
        self.report_dir = config.REPORT_DIR
        os.makedirs(self.report_dir, exist_ok=True)
        
        # Initialize video recorder if environment name provided
        if env_name and config.RECORD_BEST_POLICIES:
            self.video_recorder = BestPolicyVideoRecorder(env_name, run_name)
        else:
            self.video_recorder = None
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.dpi'] = config.FIGURE_DPI
        plt.rcParams['figure.figsize'] = config.FIGURE_SIZE
    
    def _record_best_policies_videos(self, generations: List[List[Dict]]) -> List[Dict]:
        """
        Re-record videos of the best policies for the report
        
        Args:
            generations: List of generations with policy data
            
        Returns:
            List of recorded policy info
        """
        if not self.video_recorder:
            print("    Video recorder not initialized. Skipping video recording.")
            return []
        
        return self.video_recorder.record_best_policies(generations)

    def generate_all_reports(self, all_generations, evolution_results=None):
        """
        Simple wrapper for generate_full_report compatible with main.py
        
        Args:
            all_generations: List of generations from evolution
            evolution_results: Optional dict with full evolution results (includes final_matrix)
        """
        # If evolution_results provided, use it directly
        if evolution_results is not None and isinstance(evolution_results, dict):
            if 'generations' in evolution_results:
                evo_results = evolution_results
            else:
                # Old format - just generations list
                evo_results = {
                    'final_matrix': None,
                    'generations': all_generations
                }
        else:
            # Create minimal evolution_results structure
            evo_results = {
                'final_matrix': None,
                'generations': all_generations
            }
        
        # Empty logger data (not critical for basic report)
        logger_data = {}
        
        # Call the full report generator
        self.generate_full_report(evo_results, logger_data)

    def generate_full_report(self, evolution_results: Dict, logger_data: Dict):
        """
        Generate complete report with all visualizations
        
        Args:
            evolution_results: Results from evolution engine
            logger_data: Data from logger
        """
        print("\nGenerating reports and visualizations...")
        
        # Extract data
        final_matrix = evolution_results.get('final_matrix', [])
        generations = evolution_results['generations']
        
        # Filter out null policies from generations
        filtered_generations = []
        print(f"DEBUG: len(generations)={len(generations)}, tipo={type(generations[0]) if generations else None}")
        for gen in generations:
            if isinstance(gen, dict) and 'populations' in gen:
                # Extract populations and filter None values
                pops = gen.get('populations', [])
                filtered_pops = []
                for p in pops:
                    if p is not None and 'best_reward' in p:
                        filtered_pops.append({'reward': p['best_reward'], 'population': p.get('population', 0)})
                if filtered_pops:
                    filtered_generations.append(filtered_pops)
            elif isinstance(gen, list):
                filtered_gen = [p for p in gen if p is not None]
                if filtered_gen:
                    filtered_generations.append(filtered_gen)
        
        # Use filtered generations for all visualizations
        generations = filtered_generations
        
        if not generations:
            print("  [!] No valid generations found. Skipping report generation.")
            return
        
        # Re-record best policies with video if enabled
        recorded_videos = []
        if config.RECORD_BEST_POLICIES and self.video_recorder:
            print("  Recording best policies videos...")
            recorded_videos = self._record_best_policies_videos(generations)
        # Generate all visualizations
        if final_matrix is not None:
            print("  Creating heatmap...")
            self._create_heatmap(final_matrix)
        
        print("  Creating evolution curves...")
        self._create_evolution_curves(generations)
        
        print("  Creating distribution plots...")
        self._create_distribution_plots(generations)
        
        print("  Creating box plots...")
        self._create_box_plots(generations)
        
        print("  Creating convergence analysis...")
        self._create_convergence_analysis(logger_data)
        
        print("  Creating statistical summary...")
        self._create_statistical_summary(generations)
        
        print("  Creating generation comparison...")
        self._create_generation_comparison(generations)
        
        print("  Generating final report document...")
        self._create_final_report_document(evolution_results, logger_data)
        
        print(f"\nAll reports saved to: {self.report_dir}")
    
    def _create_heatmap(self, matrix):
        """Create heatmap of final results matrix - FIXED VERSION"""
        # Check if matrix is valid
        if matrix is None or (isinstance(matrix, list) and len(matrix) == 0):
            print("    [!] No matrix data for heatmap")
            return
        if isinstance(matrix, list):
            matrix = np.array(matrix)
        if matrix.size == 0:
            print("    [!] Empty matrix for heatmap")
            return
        fig, ax = plt.subplots(figsize=(14, 8))
        if not isinstance(matrix, np.ndarray) or matrix.size == 0:
            print("    [!] No matrix data for heatmap")
            return
        
        #  CORRIGIDO: Criar labels para todas as linhas e colunas
        gen_labels = [f'Gen {i}' for i in range(matrix.shape[0])]
        pop_labels = [f'Pop {i}' for i in range(matrix.shape[1])]
        
        sns.heatmap(
            matrix,
            annot=True,
            fmt='.2f',
            cmap=config.HEATMAP_CMAP,
            cbar_kws={'label': 'Reward'},
            xticklabels=pop_labels,  #  CORRIGIDO
            yticklabels=gen_labels,  #  CORRIGIDO
            ax=ax
        )
        
        ax.set_xlabel('Population', fontsize=12)
        ax.set_ylabel('Generation', fontsize=12)
        ax.set_title('Final Reward Matrix - All Generations', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.report_dir, 'heatmap_final_matrix.png'))
        plt.close()
    
    def _create_evolution_curves(self, generations: List[List[Dict]]):
        """Create evolution curves showing progress"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Helper function to safely extract valid rewards
        def get_valid_rewards(gen):
            """Extract rewards that are not -inf, filtering out None policies"""
            return [p['reward'] for p in gen if p is not None and p['reward'] > -float('inf')]
        
        # Plot 1: Mean reward per generation
        ax = axes[0, 0]
        gen_means = []
        for gen in generations:
            rewards = get_valid_rewards(gen)
            gen_means.append(np.mean(rewards) if rewards else 0)
        
        if gen_means:
            ax.plot(range(1, len(gen_means) + 1), gen_means, marker='o', linewidth=2, markersize=8)
        ax.set_xlabel('Generation', fontsize=11)
        ax.set_ylabel('Mean Reward', fontsize=11)
        ax.set_title('Mean Reward Evolution', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Max reward per generation
        ax = axes[0, 1]
        gen_maxs = []
        for gen in generations:
            rewards = get_valid_rewards(gen)
            gen_maxs.append(np.max(rewards) if rewards else 0)
        
        if gen_maxs:
            ax.plot(range(1, len(gen_maxs) + 1), gen_maxs, marker='s', linewidth=2, 
                    markersize=8, color='green')
        ax.set_xlabel('Generation', fontsize=11)
        ax.set_ylabel('Max Reward', fontsize=11)
        ax.set_title('Best Reward Evolution', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Plot 3: Reward range per generation
        ax = axes[1, 0]
        gen_mins = []
        for gen in generations:
            rewards = get_valid_rewards(gen)
            gen_mins.append(np.min(rewards) if rewards else 0)
        
        if gen_maxs and gen_mins and gen_means:
            ax.fill_between(range(1, len(gen_maxs) + 1), gen_mins, gen_maxs, alpha=0.3)
            ax.plot(range(1, len(gen_means) + 1), gen_means, marker='o', linewidth=2, 
                    label='Mean', color='blue')
            ax.legend()
        ax.set_xlabel('Generation', fontsize=11)
        ax.set_ylabel('Reward', fontsize=11)
        ax.set_title('Reward Range Evolution', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Plot 4: Standard deviation per generation
        ax = axes[1, 1]
        gen_stds = []
        for gen in generations:
            rewards = get_valid_rewards(gen)
            if rewards and len(rewards) > 1:
                gen_stds.append(np.std(rewards))
            else:
                gen_stds.append(0)
        
        if gen_stds:
            ax.plot(range(1, len(gen_stds) + 1), gen_stds, marker='^', linewidth=2, 
                    markersize=8, color='red')
        ax.set_xlabel('Generation', fontsize=11)
        ax.set_ylabel('Standard Deviation', fontsize=11)
        ax.set_title('Reward Variability', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.report_dir, 'evolution_curves.png'))
        plt.close()
    
    def _create_distribution_plots(self, generations: List[List[Dict]]):
        """Create violin plots of reward distributions"""
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Prepare data
        data = []
        labels = []
        for gen_idx, gen in enumerate(generations):
            rewards = [p['reward'] for p in gen if p is not None and p['reward'] > -float('inf')]
            data.extend(rewards)
            labels.extend([f'Gen {gen_idx}'] * len(rewards))
        
        # Only plot if we have data
        if data:
            sns.violinplot(x=labels, y=data, ax=ax)
        ax.set_xlabel('Generation', fontsize=12)
        ax.set_ylabel('Reward', fontsize=12)
        ax.set_title('Reward Distribution by Generation', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.report_dir, 'distribution_violin.png'))
        plt.close()
    
    def _create_box_plots(self, generations: List[List[Dict]]):
        """Create box plots comparing generations"""
        fig, ax = plt.subplots(figsize=(14, 8))
        
        data = []
        for gen in generations:
            rewards = [p['reward'] for p in gen if p is not None and p['reward'] > -float('inf')]
            data.append(rewards if rewards else [0])
        
        bp = ax.boxplot(data, labels=[f'Gen {i}' for i in range(len(data))],
                        patch_artist=True, showmeans=True)
        
        # Color boxes
        colors = plt.cm.viridis(np.linspace(0, 1, len(data)))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        
        ax.set_xlabel('Generation', fontsize=12)
        ax.set_ylabel('Reward', fontsize=12)
        ax.set_title('Reward Distribution - Box Plot Comparison', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.report_dir, 'comparison_boxplot.png'))
        plt.close()
    
    def _create_convergence_analysis(self, logger_data: Dict):
        """Analyze convergence patterns"""
        # Filter valid generations (exclude generations with null populations)
        valid_gens = []
        for gen_data in logger_data.get('generations', []):
            if 'populations' in gen_data:
                # Filter out null populations
                valid_pops = [p for p in gen_data['populations'] if p is not None]
                if valid_pops:
                    valid_gens.append({**gen_data, 'populations': valid_pops})
        
        num_gens = len(valid_gens)
        if num_gens == 0:
            print("  [!] No valid generations for convergence analysis")
            return
        
        # Calculate grid size
        nrows = (num_gens + 1) // 2
        ncols = 2 if num_gens > 1 else 1
        
        fig, axes = plt.subplots(nrows, ncols, figsize=(16, 6*nrows))
        if num_gens == 1:
            axes = np.array([axes])
        axes = axes.flatten()
        
        # Analyze each generation
        for gen_idx, gen_data in enumerate(valid_gens):
            ax = axes[gen_idx]
            
            # Plot convergence for each population
            for pop_data in gen_data['populations']:
                if 'iterations' in pop_data:
                    rewards = [iter['results']['avg'] for iter in pop_data['iterations'] 
                              if iter.get('results') is not None and 'avg' in iter['results']]
                    if rewards:
                        ax.plot(rewards, alpha=0.5, linewidth=1)
            
            ax.set_xlabel('Iteration', fontsize=11)
            ax.set_ylabel('Average Reward', fontsize=11)
            ax.set_title(f'Generation {gen_idx} - Convergence Patterns', 
                        fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
        
        # Hide extra subplots
        for idx in range(num_gens, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.report_dir, 'convergence_analysis.png'))
        plt.close()
    
    def _create_statistical_summary(self, generations: List[List[Dict]]):
        """Create statistical summary table"""
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.axis('tight')
        ax.axis('off')
        
        # Prepare data
        headers = ['Generation', 'Mean', 'Std', 'Min', 'Max', 'Median', 'Q1', 'Q3']
        table_data = []
        
        for gen_idx, gen in enumerate(generations):
            rewards = [p['reward'] for p in gen if p is not None and p['reward'] > -float('inf')]
            if rewards:
                table_data.append([
                    f'Gen {gen_idx}',
                    f'{np.mean(rewards):.2f}',
                    f'{np.std(rewards):.2f}',
                    f'{np.min(rewards):.2f}',
                    f'{np.max(rewards):.2f}',
                    f'{np.median(rewards):.2f}',
                    f'{np.percentile(rewards, 25):.2f}',
                    f'{np.percentile(rewards, 75):.2f}'
                ])
            else:
                table_data.append([
                    f'Gen {gen_idx}',
                    '0.00', '0.00', '0.00', '0.00', '0.00', '0.00', '0.00'
                ])
        
        if table_data:
            table = ax.table(cellText=table_data, colLabels=headers, cellLoc='center',
                            loc='center', bbox=[0, 0, 1, 1])
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1, 2)
            
            # Style header
            for i in range(len(headers)):
                table[(0, i)].set_facecolor('#40466e')
                table[(0, i)].set_text_props(weight='bold', color='white')
        
        plt.title('Statistical Summary by Generation', fontsize=14, fontweight='bold', pad=20)
        plt.savefig(os.path.join(self.report_dir, 'statistical_summary.png'), 
                   bbox_inches='tight')
        plt.close()
    
    def _create_generation_comparison(self, generations: List[List[Dict]]):
        """Create generation-to-generation comparison"""
        fig, ax = plt.subplots(figsize=(12, 7))
        
        gen_nums = range(len(generations))
        
        for pop_idx in range(config.POPULATION_SIZE):
            rewards = []
            for gen_idx in range(len(generations)):
                if pop_idx < len(generations[gen_idx]):
                    policy = generations[gen_idx][pop_idx]
                    # Check if policy is not None before accessing reward
                    if policy is not None:
                        reward = policy['reward']
                        if reward > -float('inf'):
                            rewards.append(reward)
                        else:
                            rewards.append(None)
                    else:
                        rewards.append(None)
                else:
                    rewards.append(None)
            
            if any(r is not None for r in rewards):
                # Filter out None values for plotting
                valid_gens = [g for g, r in zip(gen_nums, rewards) if r is not None]
                valid_rewards = [r for r in rewards if r is not None]
                if valid_rewards:
                    ax.plot(valid_gens, valid_rewards, marker='o', alpha=0.3, linewidth=1)
        
        # Add mean line
        gen_means = []
        for gen in generations:
            rewards = [p['reward'] for p in gen if p is not None and p['reward'] > -float('inf')]
            gen_means.append(np.mean(rewards) if rewards else 0)
        
        if gen_means:
            ax.plot(gen_nums, gen_means, marker='s', linewidth=3, markersize=10,
                    color='red', label='Mean', zorder=10)
        
        ax.set_xlabel('Generation', fontsize=12)
        ax.set_ylabel('Reward', fontsize=12)
        ax.set_title('Individual Population Trajectories Across Generations', 
                    fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.report_dir, 'generation_trajectories.png'))
        plt.close()
    
    def _create_final_report_document(self, evolution_results: Dict, logger_data: Dict):
        """Create final text report document - FIXED VERSION"""
        lines = []
        lines.append("="*80)
        lines.append(f"FINAL EVOLUTION REPORT: {self.run_name}")
        lines.append("="*80)
        lines.append("")
        
        # Overall statistics
        if 'overall_statistics' in logger_data:
            stats = logger_data['overall_statistics']
            lines.append("OVERALL STATISTICS:")
            lines.append(f"  Total Evaluations: {stats['total_evaluations']}")
            lines.append(f"  Mean Reward: {stats['mean_reward']:.2f}")
            lines.append(f"  Max Reward: {stats['max_reward']:.2f}")
            lines.append(f"  Min Reward: {stats['min_reward']:.2f}")
            lines.append(f"  Standard Deviation: {stats['std_reward']:.2f}")
            lines.append("")
        
        # Generation-by-generation analysis
        lines.append("GENERATION ANALYSIS:")
        lines.append("")
        
        generations = evolution_results['generations']
        for gen_idx, gen in enumerate(generations):
            # Handle dict format (from JSON log)
            if isinstance(gen, dict) and 'populations' in gen:
                pops = gen.get('populations', [])
                valid_policies = [p for p in pops if p is not None and 'best_reward' in p]
                rewards = [p['best_reward'] for p in valid_policies if p['best_reward'] > -float('inf')]
            else:
                valid_policies = [p for p in gen if p is not None]
                rewards = [p['reward'] for p in valid_policies if p.get('reward', float('-inf')) > -float('inf')]
            
            lines.append(f"Generation {gen_idx}:")
            lines.append(f"  Valid Policies: {len(rewards)}/{len(valid_policies)}")
            
            if rewards:
                lines.append(f"  Mean Reward: {np.mean(rewards):.2f}")
                lines.append(f"  Std Dev: {np.std(rewards):.2f}")
                lines.append(f"  Min: {np.min(rewards):.2f}")
                lines.append(f"  Max: {np.max(rewards):.2f}")
                lines.append(f"  Median: {np.median(rewards):.2f}")
                
                # Statistical test if not first generation - FIXED
                if gen_idx > 0:
                    prev_gen = generations[gen_idx-1]
                    if isinstance(prev_gen, dict) and 'populations' in prev_gen:
                        prev_pops = prev_gen.get('populations', [])
                        prev_valid_policies = [p for p in prev_pops if p is not None and 'best_reward' in p]
                        prev_rewards = [p['best_reward'] for p in prev_valid_policies if p['best_reward'] > -float('inf')]
                    else:
                        prev_valid_policies = [p for p in prev_gen if p is not None]
                        prev_rewards = [p.get('reward', float('-inf')) for p in prev_valid_policies if p.get('reward', float('-inf')) > -float('inf')]
                    if prev_rewards and len(rewards) > 1 and len(prev_rewards) > 1:
                        t_stat, p_value = ttest_ind(rewards, prev_rewards)  #  CORRIGIDO
                        lines.append(f"  T-test vs Gen {gen_idx-1}: p-value = {p_value:.4f}")
                        if p_value < 0.05:
                            lines.append("    [*] Statistically significant difference!")
            else:
                lines.append("  No valid policies in this generation")
            lines.append("")
        
        # Best policies
        lines.append("BEST POLICIES:")
        lines.append("")
        
        all_policies = []
        for gen_idx, gen in enumerate(generations):
            # Handle dict format
            if isinstance(gen, dict) and 'populations' in gen:
                pops = gen.get('populations', [])
            else:
                pops = gen
            for pop_idx, policy in enumerate(pops):
                # Skip None policies
                if policy is None:
                    continue
                reward = policy.get('best_reward', policy.get('reward', float('-inf')))
                if reward > -float('inf'):
                    all_policies.append((gen_idx, pop_idx, reward))
        
        if all_policies:
            all_policies.sort(key=lambda x: x[2], reverse=True)
            for rank, (gen, pop, reward) in enumerate(all_policies[:10], 1):
                lines.append(f"  {rank}. Gen {gen}, Pop {pop}: Reward = {reward:.2f}")
        else:
            lines.append("  No valid policies generated")
        
        lines.append("")
        lines.append("="*80)
        lines.append("VISUALIZATIONS GENERATED:")
        lines.append("  - heatmap_final_matrix.png")
        lines.append("  - evolution_curves.png")
        lines.append("  - distribution_violin.png")
        lines.append("  - comparison_boxplot.png")
        lines.append("  - convergence_analysis.png")
        lines.append("  - statistical_summary.png")
        lines.append("  - generation_trajectories.png")
        lines.append("="*80)
        
        report_text = "\n".join(lines)
        
        # Save report
        report_file = os.path.join(self.report_dir, 'FINAL_REPORT.txt')
        with open(report_file, 'w') as f:
            f.write(report_text)
        
        # Also print to console
        print("\n" + report_text)