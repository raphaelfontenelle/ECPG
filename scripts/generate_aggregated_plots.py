#!/usr/bin/env python3
"""
Visualização Agregada - Ablation Study 10 Runs
===============================================

Gera 3 tipos de visualização:
1. Box plots comparativos (resultados finais)
2. Trajetórias médias com banda std (evolução por geração)
3. Bar chart de contribuição de features

Uso:
    python generate_aggregated_plots.py --input ablation_studies --output plots
    python generate_aggregated_plots.py --input ablation_studies --ppo ppo_baselines --output plots
"""

import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime


# Configurações visuais
plt.style.use('seaborn-v0_8-whitegrid')
FIGSIZE_BOXPLOT = (14, 6)
FIGSIZE_TRAJECTORY = (12, 6)
FIGSIZE_CONTRIBUTION = (10, 6)
DPI = 150

# Cores consistentes para cada configuração
CONFIG_COLORS = {
    'BL': '#808080',        # Cinza - baseline
    'prop': '#2ecc71',      # Verde - proposta
    'ab1': '#e74c3c',       # Vermelho
    'ab2': '#3498db',       # Azul
    'ab3': '#9b59b6',       # Roxo
    'ab4': '#f39c12',       # Laranja
    'pod_rep': '#1abc9c',   # Turquesa
    'metrics': '#e91e63',   # Rosa
    'full': '#00bcd4',      # Ciano
    'PPO': '#2c3e50',       # Azul escuro
}

CONFIG_LABELS = {
    'BL': 'Baseline',
    'prop': 'Proposta',
    'ab1': 'Sem Elitism',
    'ab2': 'Sem Aggr Mut',
    'ab3': 'Sem Video',
    'ab4': 'Sem Iter',
    'pod_rep': '+ Demo Video',
    'metrics': '+ Metrics',
    'full': 'Full',
    'PPO': 'PPO',
}

# Ordem de exibição
CONFIG_ORDER = ['BL', 'prop', 'ab1', 'ab2', 'ab3', 'ab4', 'pod_rep', 'metrics', 'PPO']

ENVIRONMENTS = ['LunarLander-v3', 'Reacher-v5']


class AggregatedVisualizer:
    """Gera visualizações agregadas dos resultados"""
    
    def __init__(self, input_dir: str, output_dir: str, ppo_dir: Optional[str] = None):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.ppo_dir = Path(ppo_dir) if ppo_dir else None
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.data = {}  # {env: {config: [values across runs]}}
        self.trajectories = {}  # {env: {config: {run: [gen_rewards]}}}
        self.ppo_data = {}  # {env: [values across runs]}
        
    def load_all_results(self, n_runs: int = 10):
        """Carrega resultados de todos os runs"""
        print(f"Carregando resultados de {n_runs} runs...")
        
        for env in ENVIRONMENTS:
            self.data[env] = {}
            self.trajectories[env] = {}
            
            for config in CONFIG_ORDER[:-1]:  # Excluir PPO aqui
                self.data[env][config] = []
                self.trajectories[env][config] = {}
        
        # Carregar cada run
        for run_id in range(1, n_runs + 1):
            run_dir = self.input_dir / f"run_{run_id:02d}"
            
            if not run_dir.exists():
                print(f"  Run {run_id:02d}: não encontrado")
                continue
            
            # Encontrar subdiretório do ablation
            ablation_dirs = list(run_dir.glob("ablation_*"))
            if not ablation_dirs:
                print(f"  Run {run_id:02d}: sem diretório ablation_*")
                continue
            
            ablation_dir = ablation_dirs[0]
            print(f"  Run {run_id:02d}: {ablation_dir.name}")
            
            # Carregar cada experimento
            for env in ENVIRONMENTS:
                for config in CONFIG_ORDER[:-1]:
                    exp_dir = ablation_dir / f"{env}_{config}"
                    
                    if not exp_dir.exists():
                        continue
                    
                    # Carregar resultado final
                    results_file = exp_dir / "results.json"
                    if results_file.exists():
                        try:
                            with open(results_file, 'r') as f:
                                results = json.load(f)
                            
                            # Extrair best_median_reward
                            if 'best_median_reward' in results:
                                value = results['best_median_reward']
                                self.data[env][config].append(value)
                        except Exception as e:
                            print(f"    Erro lendo {results_file}: {e}")
                    
                    # Carregar trajetória de gerações
                    gen_file = exp_dir / "generation_history.json"
                    if gen_file.exists():
                        try:
                            with open(gen_file, 'r') as f:
                                gen_data = json.load(f)
                            
                            # Extrair best_median por geração
                            gen_rewards = []
                            for gen in sorted(gen_data.keys(), key=lambda x: int(x)):
                                gen_info = gen_data[gen]
                                if 'best_median' in gen_info:
                                    gen_rewards.append(gen_info['best_median'])
                                elif 'best_reward' in gen_info:
                                    gen_rewards.append(gen_info['best_reward'])
                            
                            if gen_rewards:
                                self.trajectories[env][config][run_id] = gen_rewards
                        except Exception as e:
                            pass
        
        # Carregar PPO baselines
        if self.ppo_dir:
            self._load_ppo_baselines()
        
        # Resumo
        print("\nResumo dos dados carregados:")
        for env in ENVIRONMENTS:
            print(f"  {env}:")
            for config in CONFIG_ORDER:
                if config == 'PPO':
                    n = len(self.ppo_data.get(env, []))
                else:
                    n = len(self.data[env].get(config, []))
                if n > 0:
                    print(f"    {config}: {n} runs")
    
    def _load_ppo_baselines(self):
        """Carrega resultados do PPO baseline"""
        print("\nCarregando PPO baselines...")
        
        for env in ENVIRONMENTS:
            summary_file = self.ppo_dir / env / "summary.json"
            
            if summary_file.exists():
                try:
                    with open(summary_file, 'r') as f:
                        summary = json.load(f)
                    
                    self.ppo_data[env] = summary.get('all_medians', [])
                    print(f"  {env}: {len(self.ppo_data[env])} runs")
                except Exception as e:
                    print(f"  {env}: erro - {e}")
    
    def plot_boxplots(self) -> List[str]:
        """Gera box plots comparativos para cada ambiente"""
        print("\nGerando box plots...")
        saved_files = []
        
        for env in ENVIRONMENTS:
            fig, ax = plt.subplots(figsize=FIGSIZE_BOXPLOT)
            
            # Preparar dados
            plot_data = []
            labels = []
            colors = []
            
            for config in CONFIG_ORDER:
                if config == 'PPO':
                    values = self.ppo_data.get(env, [])
                else:
                    values = self.data[env].get(config, [])
                
                if len(values) > 0:
                    plot_data.append(values)
                    labels.append(CONFIG_LABELS.get(config, config))
                    colors.append(CONFIG_COLORS.get(config, '#333333'))
            
            if not plot_data:
                print(f"  {env}: sem dados")
                continue
            
            # Criar box plot
            bp = ax.boxplot(plot_data, labels=labels, patch_artist=True)
            
            # Aplicar cores
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            # Adicionar pontos individuais
            for i, (data, color) in enumerate(zip(plot_data, colors)):
                x = np.random.normal(i + 1, 0.04, size=len(data))
                ax.scatter(x, data, alpha=0.6, color='black', s=20, zorder=3)
            
            # Configurações do gráfico
            ax.set_title(f'{env} - Comparação de Configurações (n=10 runs)', fontsize=14, fontweight='bold')
            ax.set_ylabel('Reward (Mediana)', fontsize=12)
            ax.set_xlabel('Configuração', fontsize=12)
            
            # Rotacionar labels se necessário
            plt.xticks(rotation=45, ha='right')
            
            # Grid horizontal
            ax.yaxis.grid(True, linestyle='--', alpha=0.7)
            ax.set_axisbelow(True)
            
            # Adicionar linha de referência para proposta
            prop_idx = labels.index('Proposta') if 'Proposta' in labels else -1
            if prop_idx >= 0 and len(plot_data[prop_idx]) > 0:
                prop_median = np.median(plot_data[prop_idx])
                ax.axhline(y=prop_median, color=CONFIG_COLORS['prop'], 
                          linestyle='--', alpha=0.5, label=f'Proposta mediana: {prop_median:.1f}')
            
            plt.tight_layout()
            
            # Salvar
            filename = self.output_dir / f"{env}_boxplot_comparison.png"
            plt.savefig(filename, dpi=DPI, bbox_inches='tight')
            plt.close()
            
            saved_files.append(str(filename))
            print(f"  {env}: salvo em {filename}")
        
        return saved_files
    
    def plot_trajectories(self) -> List[str]:
        """Gera gráficos de trajetória média com banda de std"""
        print("\nGerando trajetórias médias...")
        saved_files = []
        
        for env in ENVIRONMENTS:
            fig, ax = plt.subplots(figsize=FIGSIZE_TRAJECTORY)
            
            has_data = False
            
            for config in ['BL', 'prop', 'ab1', 'ab2', 'ab3', 'ab4', 'pod_rep']:
                config_trajectories = self.trajectories[env].get(config, {})
                
                if len(config_trajectories) < 2:
                    continue
                
                # Encontrar comprimento mínimo (todas gerações)
                min_len = min(len(t) for t in config_trajectories.values())
                if min_len == 0:
                    continue
                
                # Alinhar trajetórias
                aligned = np.array([t[:min_len] for t in config_trajectories.values()])
                
                # Calcular média e std
                mean_traj = np.mean(aligned, axis=0)
                std_traj = np.std(aligned, axis=0)
                
                generations = np.arange(1, min_len + 1)
                color = CONFIG_COLORS.get(config, '#333333')
                label = CONFIG_LABELS.get(config, config)
                
                # Plotar média
                ax.plot(generations, mean_traj, color=color, linewidth=2, label=label)
                
                # Plotar banda de std
                ax.fill_between(generations, 
                               mean_traj - std_traj, 
                               mean_traj + std_traj,
                               color=color, alpha=0.2)
                
                has_data = True
            
            if not has_data:
                print(f"  {env}: sem dados de trajetória")
                plt.close()
                continue
            
            # Configurações
            ax.set_title(f'{env} - Evolução por Geração (média ± std, n=10)', fontsize=14, fontweight='bold')
            ax.set_xlabel('Geração', fontsize=12)
            ax.set_ylabel('Best Reward (Mediana)', fontsize=12)
            ax.legend(loc='lower right', fontsize=10)
            ax.grid(True, linestyle='--', alpha=0.7)
            
            plt.tight_layout()
            
            # Salvar
            filename = self.output_dir / f"{env}_trajectory_mean.png"
            plt.savefig(filename, dpi=DPI, bbox_inches='tight')
            plt.close()
            
            saved_files.append(str(filename))
            print(f"  {env}: salvo em {filename}")
        
        return saved_files
    
    def plot_feature_contributions(self) -> List[str]:
        """Gera bar chart de contribuição de cada feature"""
        print("\nGerando gráficos de contribuição...")
        saved_files = []
        
        for env in ENVIRONMENTS:
            # Calcular contribuições
            contributions = {}
            
            prop_values = self.data[env].get('prop', [])
            if len(prop_values) == 0:
                print(f"  {env}: sem dados de prop")
                continue
            
            prop_mean = np.mean(prop_values)
            
            # Contribuição de cada feature = prop - ablation (sem a feature)
            feature_mapping = {
                'ab1': ('Elitism', 'Sem Elitism'),
                'ab2': ('Aggressive Mutation', 'Sem Aggr Mut'),
                'ab3': ('Video Analysis', 'Sem Video'),
                'ab4': ('Iterative Refinement', 'Sem Iter'),
            }
            
            for ablation, (feature_name, _) in feature_mapping.items():
                ablation_values = self.data[env].get(ablation, [])
                if len(ablation_values) > 0:
                    ablation_mean = np.mean(ablation_values)
                    contribution = prop_mean - ablation_mean
                    ablation_std = np.std(ablation_values)
                    prop_std = np.std(prop_values)
                    # Erro combinado (simplificado)
                    combined_std = np.sqrt(prop_std**2 + ablation_std**2) / np.sqrt(len(prop_values))
                    contributions[feature_name] = (contribution, combined_std)
            
            # Adicionar Demo Video (pol_rep - prop)
            pol_rep_values = self.data[env].get('pod_rep', [])
            if len(pol_rep_values) > 0:
                pol_rep_mean = np.mean(pol_rep_values)
                contribution = pol_rep_mean - prop_mean
                contributions['Demo Video'] = (contribution, 
                                               np.sqrt(np.std(pol_rep_values)**2 + np.std(prop_values)**2) / np.sqrt(len(prop_values)))
            
            if not contributions:
                print(f"  {env}: sem contribuições calculadas")
                continue
            
            # Ordenar por contribuição
            sorted_features = sorted(contributions.items(), key=lambda x: x[1][0], reverse=True)
            
            # Criar gráfico
            fig, ax = plt.subplots(figsize=FIGSIZE_CONTRIBUTION)
            
            features = [f[0] for f in sorted_features]
            values = [f[1][0] for f in sorted_features]
            errors = [f[1][1] for f in sorted_features]
            
            # Cores baseadas em positivo/negativo
            colors = ['#2ecc71' if v > 0 else '#e74c3c' for v in values]
            
            y_pos = np.arange(len(features))
            
            bars = ax.barh(y_pos, values, xerr=errors, capsize=5,
                          color=colors, alpha=0.8, edgecolor='black')
            
            ax.set_yticks(y_pos)
            ax.set_yticklabels(features, fontsize=11)
            ax.set_xlabel('Contribuição para Reward', fontsize=12)
            ax.set_title(f'{env} - Contribuição de Cada Feature', fontsize=14, fontweight='bold')
            
            # Linha vertical em zero
            ax.axvline(x=0, color='black', linewidth=0.8)
            
            # Adicionar valores nas barras
            for bar, val in zip(bars, values):
                width = bar.get_width()
                x_pos = width + (5 if width > 0 else -5)
                ha = 'left' if width > 0 else 'right'
                ax.annotate(f'{val:.1f}',
                           xy=(width, bar.get_y() + bar.get_height()/2),
                           xytext=(3 if width > 0 else -3, 0),
                           textcoords="offset points",
                           ha=ha, va='center', fontsize=10)
            
            ax.grid(True, axis='x', linestyle='--', alpha=0.7)
            
            plt.tight_layout()
            
            # Salvar
            filename = self.output_dir / f"{env}_feature_contributions.png"
            plt.savefig(filename, dpi=DPI, bbox_inches='tight')
            plt.close()
            
            saved_files.append(str(filename))
            print(f"  {env}: salvo em {filename}")
        
        return saved_files
    
    def plot_ecpg_vs_ppo(self) -> List[str]:
        """Gera gráfico comparativo ECPG vs PPO"""
        print("\nGerando comparação ECPG vs PPO...")
        saved_files = []
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        for idx, env in enumerate(ENVIRONMENTS):
            ax = axes[idx]
            
            # Dados
            prop_values = self.data[env].get('prop', [])
            ppo_values = self.ppo_data.get(env, [])
            
            if len(prop_values) == 0 or len(ppo_values) == 0:
                ax.text(0.5, 0.5, 'Dados insuficientes', ha='center', va='center')
                ax.set_title(env)
                continue
            
            # Box plot lado a lado
            bp = ax.boxplot([prop_values, ppo_values], 
                           labels=['ECPG\n(Proposta)', 'PPO\n(Baseline)'],
                           patch_artist=True)
            
            colors = [CONFIG_COLORS['prop'], CONFIG_COLORS['PPO']]
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            # Pontos individuais
            for i, (data, color) in enumerate(zip([prop_values, ppo_values], colors)):
                x = np.random.normal(i + 1, 0.04, size=len(data))
                ax.scatter(x, data, alpha=0.6, color='black', s=30, zorder=3)
            
            # Estatísticas
            prop_mean = np.mean(prop_values)
            prop_std = np.std(prop_values)
            ppo_mean = np.mean(ppo_values)
            ppo_std = np.std(ppo_values)
            
            # Título com estatísticas
            ax.set_title(f'{env}\nECPG: {prop_mean:.1f}±{prop_std:.1f} | PPO: {ppo_mean:.1f}±{ppo_std:.1f}',
                        fontsize=12, fontweight='bold')
            ax.set_ylabel('Reward (Mediana)', fontsize=11)
            ax.yaxis.grid(True, linestyle='--', alpha=0.7)
        
        plt.suptitle('ECPG vs PPO - Comparação com 10 Runs', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        # Salvar
        filename = self.output_dir / "ecpg_vs_ppo_comparison.png"
        plt.savefig(filename, dpi=DPI, bbox_inches='tight')
        plt.close()
        
        saved_files.append(str(filename))
        print(f"  Salvo em {filename}")
        
        return saved_files
    
    def generate_all_plots(self) -> Dict[str, List[str]]:
        """Gera todas as visualizações"""
        results = {
            'boxplots': self.plot_boxplots(),
            'trajectories': self.plot_trajectories(),
            'contributions': self.plot_feature_contributions(),
            'ecpg_vs_ppo': self.plot_ecpg_vs_ppo(),
        }
        
        total = sum(len(v) for v in results.values())
        print(f"\nTotal: {total} gráficos gerados em {self.output_dir}/")
        
        return results


def main():
    parser = argparse.ArgumentParser(description='Visualização Agregada - Ablation Study')
    parser.add_argument('--input', type=str, default='ablation_studies',
                       help='Diretório com resultados dos runs')
    parser.add_argument('--ppo', type=str, default='ppo_baselines',
                       help='Diretório com resultados PPO')
    parser.add_argument('--output', type=str, default='aggregated_plots',
                       help='Diretório de saída')
    parser.add_argument('--n-runs', type=int, default=10,
                       help='Número de runs')
    
    args = parser.parse_args()
    
    print("="*60)
    print("VISUALIZAÇÃO AGREGADA - ABLATION STUDY")
    print("="*60)
    
    visualizer = AggregatedVisualizer(
        input_dir=args.input,
        output_dir=args.output,
        ppo_dir=args.ppo
    )
    
    visualizer.load_all_results(n_runs=args.n_runs)
    results = visualizer.generate_all_plots()
    
    print("\n" + "="*60)
    print("COMPLETO!")
    print("="*60)


if __name__ == "__main__":
    main()
