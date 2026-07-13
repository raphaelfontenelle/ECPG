"""
Best Policy Recorder - Re-records top policies with video for reports
Solves the issue of VIDEO_ANALYSIS_MODE='last_only' not capturing best policies
"""

import os
import shutil
from typing import List, Dict, Tuple
import config
from executor import PolicyExecutor


class BestPolicyRecorder:
    def __init__(self, env_name: str, output_dir: str):
        """
        Initialize best policy recorder
        
        Args:
            env_name: Name of the environment
            output_dir: Base output directory (e.g., outputs/Reacher-v5_20251111_123456)
        """
        self.env_name = env_name
        self.output_dir = output_dir
        self.executor = PolicyExecutor(env_name)
        
        # Create videos subdirectory in reports
        self.report_videos_dir = os.path.join(output_dir, 'reports', 'videos')
        os.makedirs(self.report_videos_dir, exist_ok=True)
        
        self.policy_dir = os.path.join(output_dir, 'policies')
    
    def find_best_policies(self, generations: List[List[Dict]], top_n: int = 3) -> List[Tuple[int, int, float, str]]:
        """
        Find top N best policies across all generations
        
        Args:
            generations: List of generations with policies
            top_n: Number of top policies to find
            
        Returns:
            List of tuples (gen, pop, reward, code)
        """
        all_policies = []
        
        for gen_idx, generation in enumerate(generations):
            if not isinstance(generation, list):
                continue
                
            for pop_idx, policy in enumerate(generation):
                if policy is None:
                    continue
                    
                reward = policy.get('reward', -float('inf'))
                code = policy.get('code', '')
                
                if reward > -float('inf') and code:
                    all_policies.append((gen_idx, pop_idx, reward, code))
        
        # Sort by reward (descending)
        all_policies.sort(key=lambda x: x[2], reverse=True)
        
        # Return top N
        return all_policies[:top_n]
    
    def record_best_policies(self, generations: List[List[Dict]], top_n: int = 3) -> Dict:
        """
        Re-record top N policies with video for the report
        
        Args:
            generations: List of generations with policies
            top_n: Number of top policies to record
            
        Returns:
            Dict with recording results
        """
        print("\n" + "="*80)
        print("RE-RECORDING BEST POLICIES FOR REPORT")
        print("="*80)
        
        best_policies = self.find_best_policies(generations, top_n)
        
        if not best_policies:
            print("No valid policies found to record")
            return {'recorded': 0, 'policies': []}
        
        print(f"Found {len(best_policies)} top policies to record:")
        for i, (gen, pop, reward, _) in enumerate(best_policies, 1):
            print(f"  {i}. Gen {gen}, Pop {pop}: Reward = {reward:.2f}")
        
        recorded = []
        
        for rank, (gen, pop, reward, code) in enumerate(best_policies, 1):
            print(f"\nRecording policy #{rank} (Gen {gen}, Pop {pop})...")
            
            # Video filename
            video_name = f"best_{rank}_gen{gen}_pop{pop}_reward{reward:.0f}"
            
            # Execute and record
            success, results, error = self.executor.execute_policy(
                code,
                record_video=True,
                video_name=video_name,
                generation_number=gen
            )
            
            if success:
                # Move video to reports/videos/
                source_video = os.path.join(config.VIDEO_DIR, f"{video_name}.mp4")
                dest_video = os.path.join(self.report_videos_dir, f"{video_name}.mp4")
                
                if os.path.exists(source_video):
                    shutil.copy2(source_video, dest_video)
                    print(f"   Video saved: {dest_video}")
                    
                    recorded.append({
                        'rank': rank,
                        'generation': gen,
                        'population': pop,
                        'reward': reward,
                        'video_path': dest_video,
                        're_evaluated_reward': results['avg']
                    })
                else:
                    print(f"   Video not found: {source_video}")
            else:
                print(f"   Failed to re-execute policy: {error}")
        
        print("\n" + "="*80)
        print(f"RE-RECORDING COMPLETE: {len(recorded)}/{len(best_policies)} policies recorded")
        print("="*80)
        
        return {
            'recorded': len(recorded),
            'policies': recorded
        }
    
    def create_summary_file(self, recording_results: Dict):
        """
        Create a summary file with best policies info
        
        Args:
            recording_results: Results from record_best_policies
        """
        summary_file = os.path.join(self.report_videos_dir, 'BEST_POLICIES_SUMMARY.txt')
        
        lines = []
        lines.append("="*80)
        lines.append("BEST POLICIES - VIDEO RECORDINGS")
        lines.append("="*80)
        lines.append(f"Environment: {self.env_name}")
        lines.append(f"Total Recorded: {recording_results['recorded']}")
        lines.append("")
        
        for policy in recording_results['policies']:
            lines.append(f"Rank #{policy['rank']}:")
            lines.append(f"  Generation: {policy['generation']}")
            lines.append(f"  Population: {policy['population']}")
            lines.append(f"  Original Reward: {policy['reward']:.2f}")
            lines.append(f"  Re-evaluated Reward: {policy['re_evaluated_reward']:.2f}")
            lines.append(f"  Video: {os.path.basename(policy['video_path'])}")
            lines.append("")
        
        lines.append("="*80)
        
        with open(summary_file, 'w') as f:
            f.write("\n".join(lines))
        
        print(f"\nSummary saved: {summary_file}")