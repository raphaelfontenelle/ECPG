"""
Best Policy Video Recorder
Re-records videos of the best policies for report visualization
"""

import os
import shutil
from typing import List, Dict
import config
from executor import PolicyExecutor


class BestPolicyVideoRecorder:
    """Records videos of top-performing policies for report inclusion"""
    
    def __init__(self, env_name: str, run_name: str):
        """
        Initialize the best policy video recorder
        
        Args:
            env_name: Environment name
            run_name: Run name for organizing output
        """
        self.env_name = env_name
        self.run_name = run_name
        self.executor = PolicyExecutor(env_name)
        
        # Create videos directory inside report dir
        self.report_videos_dir = os.path.join(config.REPORT_DIR, 'videos')
        os.makedirs(self.report_videos_dir, exist_ok=True)
    
    def record_best_policies(self, generations: List[List[Dict]]) -> List[Dict]:
        """
        Identify and re-record videos of the best policies
        
        Args:
            generations: List of generations, each containing policy dictionaries
            
        Returns:
            List of dictionaries with info about recorded policies
        """
        print(f"\n{'='*60}")
        print("RECORDING BEST POLICIES VIDEOS")
        print(f"{'='*60}\n")
        
        # Extract all valid policies with their locations
        all_policies = []
        for gen_idx, gen in enumerate(generations):
            for pop_idx, policy in enumerate(gen):
                if policy is not None and policy.get('reward', -float('inf')) > -float('inf'):
                    all_policies.append({
                        'gen': gen_idx,
                        'pop': pop_idx,
                        'reward': policy['reward'],
                        'policy': policy
                    })
        
        if not all_policies:
            print("    No valid policies found to record")
            return []
        
        # Sort by reward (best first)
        all_policies.sort(key=lambda x: x['reward'], reverse=True)
        
        # Take top N policies
        num_to_record = min(config.NUM_BEST_POLICIES_TO_RECORD, len(all_policies))
        top_policies = all_policies[:num_to_record]
        
        print(f"  Recording top {num_to_record} policies:")
        for i, pol_info in enumerate(top_policies, 1):
            print(f"    {i}. Gen {pol_info['gen']}, Pop {pol_info['pop']}: "
                  f"Reward = {pol_info['reward']:.2f}")
        
        # Record videos for each top policy
        recorded_policies = []
        
        for rank, pol_info in enumerate(top_policies, 1):
            gen = pol_info['gen']
            pop = pol_info['pop']
            reward = pol_info['reward']
            
            print(f"\n  [{rank}/{num_to_record}] Recording Gen {gen} Pop {pop} (reward: {reward:.2f})...")
            
            # Find the policy code file
            policy_code = self._load_policy_code(gen, pop)
            
            if policy_code is None:
                print(f"      Could not find policy file for Gen {gen} Pop {pop}")
                continue
            
            # Record video with a clear name
            video_name = f"best_rank{rank}_gen{gen}_pop{pop}"
            
            try:
                success, results, error = self.executor.execute_policy(
                    policy_code,
                    record_video=True,
                    video_name=video_name,
                    generation_number=gen
                )
                
                if success:
                    # Move video to report directory
                    source_video = os.path.join(config.VIDEO_DIR, f"{video_name}.mp4")
                    dest_video = os.path.join(self.report_videos_dir, f"rank{rank}_gen{gen}_pop{pop}.mp4")
                    
                    if os.path.exists(source_video):
                        shutil.copy2(source_video, dest_video)
                        print(f"     Video saved: rank{rank}_gen{gen}_pop{pop}.mp4")
                        
                        recorded_policies.append({
                            'rank': rank,
                            'gen': gen,
                            'pop': pop,
                            'reward': reward,
                            'video_path': dest_video,
                            're_recorded_reward': results['avg']
                        })
                    else:
                        print(f"      Video file not found: {source_video}")
                else:
                    print(f"    âŒ Failed to re-record: {error[:100] if error else 'Unknown error'}")
                    
            except Exception as e:
                print(f"    âŒ Exception during recording: {str(e)}")
        
        print(f"\n{'='*60}")
        print(f"COMPLETED: {len(recorded_policies)}/{num_to_record} videos successfully recorded")
        print(f"Videos saved to: {self.report_videos_dir}")
        print(f"{'='*60}\n")
        
        return recorded_policies
    
    def _load_policy_code(self, gen: int, pop: int) -> str:
        """
        Load policy code from saved files
        
        Args:
            gen: Generation number
            pop: Population number
            
        Returns:
            Policy code string or None if not found
        """
        # Try to find the best iteration for this gen/pop
        # Strategy: look for the highest iteration number
        
        policy_files = []
        policy_dir = config.POLICY_DIR
        for file in os.listdir(policy_dir):
            if file.startswith(f"gen{gen}_pop{pop}_iter") and file.endswith('.py'):
                policy_files.append(file)
        
        if not policy_files:
            return None
        
        # Sort by iteration number (highest first)
        policy_files.sort(reverse=True)
        
        # Load the best iteration
        policy_path = os.path.join(policy_dir, policy_files[0])
        
        try:
            with open(policy_path, 'r') as f:
                return f.read()
        except Exception as e:
            print(f"    Error loading policy from {policy_path}: {str(e)}")
            return None
    
    def get_video_paths(self) -> List[str]:
        """Get list of all recorded video paths in the report directory"""
        if not os.path.exists(self.report_videos_dir):
            return []
        
        videos = [os.path.join(self.report_videos_dir, f) 
                 for f in os.listdir(self.report_videos_dir) 
                 if f.endswith('.mp4')]
        
        return sorted(videos)