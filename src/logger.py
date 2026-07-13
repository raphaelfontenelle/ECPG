"""
Logging System for Evolution Process
FIXED VERSION - saves policies to /policies subdirectory
NO CIRCULAR IMPORTS
"""

import os
import json
import datetime
from typing import Dict, Any, List
import config


class EvolutionLogger:
    def __init__(self, run_name: str):
        """
        Initialize logger
        
        Args:
            run_name: Name for this run (e.g., "LunarLander_Claude_20240104")
        """
        self.run_name = run_name
        # Log dir ja aponta para o diretorio correto (outputs/{run_id}/logs)
        self.log_dir = config.LOG_DIR
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Policy dir tambem ja aponta para o diretorio correto
        self.policy_dir = config.POLICY_DIR
        os.makedirs(self.policy_dir, exist_ok=True)
        
        # Initialize log structure
        self.log_data = {
            'run_name': run_name,
            'start_time': datetime.datetime.now().isoformat(),
            'generations': []
        }
    
    def log_generation_start(self, gen_num: int):
        """Log start of a generation - pre-allocates all populations."""
        import config
        gen_data = {
            'generation': gen_num,
            'start_time': datetime.datetime.now().isoformat(),
            'populations': [None] * config.POPULATION_SIZE  # pre-allocate to avoid IndexError
        }
        self.log_data['generations'].append(gen_data)
    
    def log_population_start(self, gen_num: int, pop_num: int):
        """Log start of a population evolution - uses direct index."""
        pop_data = {
            'population': pop_num,
            'start_time': datetime.datetime.now().isoformat(),
            'iterations': []
        }
        # Policy dir tambem ja aponta para o diretorio correto
        self.log_data['generations'][gen_num]['populations'][pop_num] = pop_data
    
    def log_iteration(self, gen_num: int, pop_num: int, iteration: int, 
                     results: Dict, code: str, error: str = None):
        """
        Log a single iteration - FIXED to save in /policies
        
        Args:
            gen_num: Generation number
            pop_num: Population number
            iteration: Iteration number
            results: Results dictionary from execution
            code: Policy code
            error: Error message if any
        """
        iter_data = {
            'iteration': iteration,
            'timestamp': datetime.datetime.now().isoformat(),
            'results': results,
            'error': error,
            'code_length': len(code) if code else 0
        }
        
        # Policy dir tambem ja aponta para o diretorio correto
        if code:
            code_file = os.path.join(
                self.policy_dir,
                f'gen{gen_num}_pop{pop_num}_iter{iteration}_policy.py'
            )
            with open(code_file, 'w') as f:
                f.write(code)
            iter_data['code_file'] = code_file
        
        self.log_data['generations'][gen_num]['populations'][pop_num]['iterations'].append(iter_data)
        self._save()
    
    def log_population_end(self, gen_num: int, pop_num: int, best_reward: float):
        """Log end of population evolution"""
        self.log_data['generations'][gen_num]['populations'][pop_num]['end_time'] = \
            datetime.datetime.now().isoformat()
        self.log_data['generations'][gen_num]['populations'][pop_num]['best_reward'] = best_reward
        self._save()
    
    def log_generation_end(self, gen_num: int):
        """Log end of generation"""
        self.log_data['generations'][gen_num]['end_time'] = datetime.datetime.now().isoformat()
        
        # Calculate generation statistics
        pop_best_rewards = [
            pop['best_reward'] 
            for pop in self.log_data['generations'][gen_num]['populations']
            if pop is not None and 'best_reward' in pop  # filter out None entries
        ]
        
        if pop_best_rewards:
            self.log_data['generations'][gen_num]['statistics'] = {
                'mean_best_reward': sum(pop_best_rewards) / len(pop_best_rewards),
                'max_reward': max(pop_best_rewards),
                'min_reward': min(pop_best_rewards)
            }
        
        self._save()
    
    def log_run_end(self):
        """Log end of entire run"""
        self.log_data['end_time'] = datetime.datetime.now().isoformat()
        
        # Calculate overall statistics
        all_best_rewards = []
        for gen in self.log_data['generations']:
            for pop in gen['populations']:
                if pop is not None and 'best_reward' in pop:
                    all_best_rewards.append(pop['best_reward'])
        
        if all_best_rewards:
            self.log_data['overall_statistics'] = {
                'total_evaluations': len(all_best_rewards),
                'mean_reward': sum(all_best_rewards) / len(all_best_rewards),
                'max_reward': max(all_best_rewards),
                'min_reward': min(all_best_rewards),
                'std_reward': self._calculate_std(all_best_rewards)
            }
        
        self._save()
    
    def _save(self):
        """Save log data to JSON file"""
        log_file = os.path.join(self.log_dir, 'evolution_log.json')
        with open(log_file, 'w') as f:
            json.dump(self.log_data, f, indent=2)
    
    def _calculate_std(self, values: List[float]) -> float:
        """Calculate standard deviation"""
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
        return variance ** 0.5
    
    def get_best_policies(self) -> List[Dict]:
        """
        Get best policy from each population
        
        Returns:
            List of dictionaries with best policy info
        """
        best_policies = []
        
        for gen_num, gen in enumerate(self.log_data['generations']):
            for pop_num, pop in enumerate(gen['populations']):
                if pop is not None and 'iterations' in pop and pop['iterations']:
                    # Find best iteration
                    best_iter = max(
                        pop['iterations'],
                        key=lambda x: x['results']['avg'] if x['results'] else -float('inf')
                    )
                    
                    best_policies.append({
                        'generation': gen_num,
                        'population': pop_num,
                        'reward': best_iter['results']['avg'],
                        'code_file': best_iter.get('code_file')
                    })
        
        return best_policies
    
    def export_summary(self) -> str:
        """
        Export a text summary of the run
        
        Returns:
            Summary string
        """
        lines = []
        lines.append("="*80)
        lines.append(f"EVOLUTION RUN SUMMARY: {self.run_name}")
        lines.append("="*80)
        lines.append(f"Start: {self.log_data['start_time']}")
        lines.append(f"End: {self.log_data.get('end_time', 'In Progress')}")
        lines.append("")
        
        if 'overall_statistics' in self.log_data:
            stats = self.log_data['overall_statistics']
            lines.append("OVERALL STATISTICS:")
            lines.append(f"  Total Evaluations: {stats['total_evaluations']}")
            lines.append(f"  Mean Reward: {stats['mean_reward']:.2f}")
            lines.append(f"  Max Reward: {stats['max_reward']:.2f}")
            lines.append(f"  Min Reward: {stats['min_reward']:.2f}")
            lines.append(f"  Std Dev: {stats['std_reward']:.2f}")
            lines.append("")
        
        lines.append("GENERATION SUMMARY:")
        for gen in self.log_data['generations']:
            gen_num = gen['generation']
            if 'statistics' in gen:
                stats = gen['statistics']
                lines.append(f"\n  Generation {gen_num}:")
                lines.append(f"    Mean Best: {stats['mean_best_reward']:.2f}")
                lines.append(f"    Max: {stats['max_reward']:.2f}")
                lines.append(f"    Min: {stats['min_reward']:.2f}")
        
        lines.append("\n" + "="*80)
        
        summary = "\n".join(lines)
        
        # Save to file
        summary_file = os.path.join(self.log_dir, 'summary.txt')
        with open(summary_file, 'w') as f:
            f.write(summary)
        
        return summary