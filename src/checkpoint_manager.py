"""
Checkpoint Manager for Evolution System
Auto-saves progress and enables recovery from interruptions
"""

import json
import os
import time
from typing import Dict, Optional, List
from datetime import datetime
import config


class CheckpointManager:
    """Manages checkpoints for evolution process"""
    
    def __init__(self, output_dir: str):
        """
        Initialize checkpoint manager
        
        Args:
            output_dir: Base output directory for the experiment (e.g., outputs/Reacher-v5_20251110_171529)
        """
        self.output_dir = output_dir
        # Criar checkpoints no diretorio base do run
        self.checkpoint_dir = os.path.join(output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        self.checkpoint_file = os.path.join(self.checkpoint_dir, "experiment_state.json")
        self.last_save_time = time.time()
        self.save_interval = config.CHECKPOINT_SAVE_INTERVAL  # Usar valor do config
        
    def should_save(self) -> bool:
        """Check if enough time has passed to save a checkpoint"""
        return (time.time() - self.last_save_time) >= self.save_interval
    
    def save_checkpoint(self, state: Dict) -> None:
        """
        Save current state to checkpoint file
        
        Args:
            state: Dictionary containing current evolution state
                   Must include: generation, population_idx, iteration, etc.
        """
        state['timestamp'] = datetime.now().isoformat()
        state['save_time'] = time.time()
        
        # Save to file
        try:
            with open(self.checkpoint_file, 'w') as f:
                json.dump(state, f, indent=2)
            self.last_save_time = time.time()
            print(f"\n[CHECKPOINT] State saved at Gen {state['generation']}, Pop {state['population_idx']}")
        except Exception as e:
            print(f"[WARNING] Failed to save checkpoint: {e}")
    
    def load_checkpoint(self) -> Optional[Dict]:
        """
        Load checkpoint from file if it exists
        
        Returns:
            State dictionary or None if no checkpoint exists
        """
        if not os.path.exists(self.checkpoint_file):
            return None
        
        try:
            with open(self.checkpoint_file, 'r') as f:
                state = json.load(f)
            
            print(f"\n[CHECKPOINT] Found checkpoint from {state.get('timestamp', 'unknown time')}")
            print(f"             Generation: {state['generation']}, Population: {state['population_idx']}")
            return state
        except Exception as e:
            print(f"[WARNING] Failed to load checkpoint: {e}")
            return None
    
    def clear_checkpoint(self) -> None:
        """Remove checkpoint file after successful completion"""
        if os.path.exists(self.checkpoint_file):
            try:
                os.remove(self.checkpoint_file)
                print("\n[CHECKPOINT] Cleared after successful completion")
            except Exception as e:
                print(f"[WARNING] Failed to clear checkpoint: {e}")
    
    def checkpoint_exists(self) -> bool:
        """Check if a checkpoint file exists"""
        return os.path.exists(self.checkpoint_file)


def prompt_user_for_recovery(checkpoint_manager: CheckpointManager) -> tuple:
    """
    Ask user if they want to resume from checkpoint
    
    Args:
        checkpoint_manager: CheckpointManager instance
        
    Returns:
        Tuple of (should_resume: bool, checkpoint_data: dict or None)
    """
    # Check if checkpoint exists
    if not checkpoint_manager.checkpoint_exists():
        return False, None
    
    # Load checkpoint data
    checkpoint_data = checkpoint_manager.load_checkpoint()
    if not checkpoint_data:
        return False, None
    
    print("\n" + "="*60)
    print("[CHECKPOINT] CHECKPOINT DETECTED")
    print("="*60)
    print(f"Generation: {checkpoint_data.get('generation', '?')}")
    print(f"Timestamp: {checkpoint_data.get('timestamp', '?')}")
    
    response = input("\nDo you want to RESUME from checkpoint? (y/n): ").strip().lower()
    
    if response in ['y', 'yes']:
        print("\n[OK] Resuming from checkpoint...")
        return True, checkpoint_data
    else:
        print("\n[SKIP] Starting fresh experiment...")
        return False, None


class AutoSaveWrapper:
    """Wrapper to automatically save checkpoints during evolution"""
    
    def __init__(self, checkpoint_manager: CheckpointManager):
        self.checkpoint_manager = checkpoint_manager
    
    def maybe_save(self, state: Dict) -> None:
        """
        Save checkpoint if enough time has passed
        
        Args:
            state: Current evolution state
        """
        if self.checkpoint_manager.should_save():
            self.checkpoint_manager.save_checkpoint(state)


# Recovery helper functions
def recover_generation_data(output_dir: str, generation: int) -> List[Dict]:
    """
    Recover policies from a specific generation
    
    Args:
        output_dir: Experiment output directory
        generation: Generation number to recover
        
    Returns:
        List of policy dictionaries with code and rewards
    """
    policies = []
    policy_dir = os.path.join(output_dir, "policies")
    
    if not os.path.exists(policy_dir):
        return policies
    
    # Look for policy files from this generation
    for filename in os.listdir(policy_dir):
        if filename.startswith(f"gen{generation}_pop") and filename.endswith(".py"):
            policy_path = os.path.join(policy_dir, filename)
            
            # Read policy code
            with open(policy_path, 'r') as f:
                code = f.read()
            
            # Try to find corresponding reward in logs
            # This is a simplified version - you might need to parse logs more carefully
            policies.append({
                'code': code,
                'reward': -float('inf'),  # Will be re-evaluated if needed
                'filename': filename
            })
    
    return policies


def validate_checkpoint_state(state: Dict) -> bool:
    """
    Validate that checkpoint state has all required fields
    
    Args:
        state: Checkpoint state dictionary
        
    Returns:
        True if valid, False otherwise
    """
    required_fields = ['generation', 'population_idx', 'iteration', 'timestamp']
    
    for field in required_fields:
        if field not in state:
            print(f"[ERROR] Checkpoint missing required field: {field}")
            return False
    
    return True


# Usage example:
if __name__ == "__main__":
    # Test checkpoint manager
    manager = CheckpointManager("/tmp/test_checkpoint")
    
    # Save a test state
    test_state = {
        'generation': 5,
        'population_idx': 10,
        'iteration': 3,
        'best_reward': 42.0
    }
    
    manager.save_checkpoint(test_state)
    print("[OK] Checkpoint saved")
    
    # Load it back
    loaded = manager.load_checkpoint()
    print(f"[OK] Checkpoint loaded: {loaded}")
    
    # Clear it
    manager.clear_checkpoint()
    print("[OK] Checkpoint cleared")