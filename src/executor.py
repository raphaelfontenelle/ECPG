"""
Policy Executor - FINAL CORRECTED VERSION
==========================================
Supports discrete and continuous action spaces
Records videos in execute_policy() and record_best_episode()
Video analysis works in ALL environments
MUJOCO_GL hardcoded for Mac compatibility
Uses MEDIAN (not mean) for reward evaluation as per advisor request
"""

import os
import sys
import subprocess
import tempfile
import shutil
import numpy as np
import ast
import re
import time
from typing import Dict, Tuple, Optional
import config
from video_analyzer import VideoAnalyzer
from metrics_calculator import MetricsCalculator


def validate_action_type_compliance(
    policy_code: str, 
    is_discrete: bool,
    env_name: str
) -> Tuple[bool, str]:
    """
    Validates that generated policy code respects environment action space type.
    
    This validation layer serves two purposes:
    1. System robustness: Prevents crashes from type mismatches
    2. LLM feedback loop: Detects errors and provides corrective feedback
    
    IMPORTANT: This validator DETECTS errors but does NOT fix them.
    Invalid policies are rejected and the LLM receives error feedback,
    maintaining scientific validity while ensuring system stability.
    
    Methodology:
    ------------
    For DISCRETE action spaces:
        - Policy MUST return: int or np.integer
        - Policy MUST NOT return: np.array, list, float array
    
    For CONTINUOUS action spaces:
        - Policy MUST return: np.array
        - Policy MUST NOT return: scalar int or float
    
    This addresses a documented limitation of open-source LLMs (e.g., QWEN3)
    which have lower instruction-following capability compared to proprietary
    models (e.g., Claude). See thesis Section 4.3 for comparative analysis.
    
    Args:
        policy_code: Generated policy source code
        is_discrete: True if environment has discrete action space
        env_name: Environment name (for logging)
        
    Returns:
        (is_valid, error_message): 
            - (True, "") if code is compliant
            - (False, error_description) if violation detected
            
    Examples:
        >>> # Discrete environment
        >>> code = "return int(action)"
        >>> validate_action_type_compliance(code, True, "LunarLander-v3")
        (True, "")
        
        >>> # Discrete environment with WRONG return
        >>> code = "return np.array([action])"
        >>> validate_action_type_compliance(code, True, "LunarLander-v3")
        (False, "Discrete action space requires scalar integer, found array return")
        
    References:
        - EUREKA paper (Ma et al., 2023): Reward function evolution
        - This work: Extension to direct policy code generation
        - See thesis Chapter 4 for validation architecture discussion
    """
    # Pattern detection for return statements
    return_pattern = r'return\s+([^#\n]+)'
    returns = re.findall(return_pattern, policy_code)
    
    if not returns:
        return False, "No return statement found in __call__ method"
    
    if is_discrete:
        # DISCRETE: Check for problematic array returns
        problematic_patterns = [
            (r'np\.full\s*\(', "np.full()"),
            (r'np\.array\s*\(\s*\[', "np.array([...])"),
            (r'return\s+\[', "list [...]"),
        ]
        
        for pattern, pattern_name in problematic_patterns:
            if re.search(pattern, policy_code):
                return False, (
                    f"ACTION TYPE MISMATCH - Discrete action space violation\n"
                    f"Environment: {env_name} (discrete, expects scalar integer 0 to n-1)\n"
                    f"Detected: {pattern_name} in return statement\n"
                    f"Required: return int(action)  # Single integer\n"
                    f"Found pattern suggests continuous action return in discrete environment"
                )
        
        # Check if returns look like they return integers
        # This is a softer check - we look for explicit int() calls or integer literals
        has_int_return = any(
            'int(' in ret or ret.strip().isdigit() 
            for ret in returns
        )
        
        if not has_int_return:
            # Warning but not failure - might be a variable that's already int
            # We'll let runtime catch this if it's truly wrong
            pass
            
    else:
        # CONTINUOUS: Check for missing array returns
        problematic_patterns = [
            (r'return\s+\d+\s*(?:#|$|\n)', "scalar integer"),
            (r'return\s+int\s*\(', "int() conversion"),
        ]
        
        for pattern, pattern_name in problematic_patterns:
            if re.search(pattern, policy_code):
                return False, (
                    f"ACTION TYPE MISMATCH - Continuous action space violation\n"
                    f"Environment: {env_name} (continuous, expects numpy array)\n"
                    f"Detected: {pattern_name} in return statement\n"
                    f"Required: return np.array([...])  # NumPy array\n"
                    f"Found pattern suggests discrete action return in continuous environment"
                )
        
        # Check for np.array or np.zeros/ones/full returns
        has_array_return = any(
            'np.array' in ret or 'np.' in ret
            for ret in returns
        )
        
        # NEW: If return is a variable, check if it was assigned with np.
        # This handles common patterns like:
        #   action = np.clip(np.array([...]), -1.0, 1.0)
        #   return action
        # or:
        #   action = np.zeros(2)
        #   action[0] = some_value
        #   return action
        if not has_array_return:
            for ret in returns:
                # Get the base variable name (handle action[0], action.clip(), etc)
                var_name = ret.strip().split('[')[0].split('(')[0].split('.')[0].strip()
                # Check if variable was assigned with np.array/np.clip/np.zeros etc
                if re.search(rf'\b{re.escape(var_name)}\s*=\s*np\.', policy_code):
                    has_array_return = True
                    break
        
        if not has_array_return:
            # Stricter for continuous - should have np.array
            return False, (
                f"ACTION TYPE MISMATCH - Continuous action space violation\n"
                f"Environment: {env_name} (continuous, expects numpy array)\n"
                f"No np.array return detected\n"
                f"Required: return np.array([...])  # NumPy array"
            )
    
    return True, ""


class PolicyExecutor:
    def __init__(self, env_name: str, video_dir: Optional[str] = None):
        self.env_name = env_name
        self.temp_dir = tempfile.mkdtemp()
        self.video_dir = video_dir or config.VIDEO_DIR
        self.video_analyzer = VideoAnalyzer(env_name, self.video_dir)
        self.metrics_calculator = MetricsCalculator(env_name)
        
        # Detect action space type (discrete vs continuous)
        self.is_discrete = self._detect_action_space_type()
        
        # Load constraint configuration for this environment
        self.constraint_config = self._get_constraint_config()
    
    def _detect_action_space_type(self) -> bool:
        """
        Detect if environment has discrete or continuous action space.
        
        This information is used by the action type validator to ensure
        generated policies return appropriate action types.
        
        Returns:
            True if discrete, False if continuous
        """
        try:
            import gymnasium as gym
            env = gym.make(self.env_name)
            is_discrete = hasattr(env.action_space, 'n')
            env.close()
            return is_discrete
        except Exception as e:
            print(f"[WARNING] Could not detect action space type for {self.env_name}: {e}")
            # Default to False (continuous) to avoid false rejections
            return False
    
    def _get_constraint_config(self) -> Optional[Dict]:
        """Get constraint configuration for the current environment"""
        if not config.ENABLE_POLICY_QUALITY_CONSTRAINTS:
            return None
        
        if self.env_name in config.CONSTRAINT_CONFIGS:
            return config.CONSTRAINT_CONFIGS[self.env_name]
        else:
            print(f"[WARNING] No constraint config for {self.env_name}, using defaults")
            return config.DEFAULT_CONSTRAINT_CONFIG
    
    def _validate_policy_quality(self, metrics: Dict, generation_number: int = 0) -> Tuple[bool, str]:
        """
        Validate policy quality based on objective metrics.
        Returns (is_valid, rejection_reason)
        
        If ENABLE_POLICY_QUALITY_CONSTRAINTS is False, always returns (True, "")
        If generation_number < CONSTRAINT_WARMUP_GENERATIONS, always returns (True, "")
        Otherwise, validates based on environment-specific constraints.
        """
        if self.constraint_config is None:
            return True, ""
        
        # Check if we're in warm-up period
        if generation_number < config.CONSTRAINT_WARMUP_GENERATIONS:
            return True, ""  # Skip validation during warm-up
        
        # Validate height (if applicable for this environment)
        if self.constraint_config.get('check_height', False):
            min_height = self.constraint_config['min_height']
            if metrics['avg_height'] < min_height:
                return False, f"Body too low: {metrics['avg_height']:.3f}m < {min_height}m (target: body elevated)"
        
        # Validate joint activity
        if self.constraint_config.get('check_joint_activity', False):
            joint_activity = metrics['joint_activity']
            min_activity = self.constraint_config['min_joint_activity']
            max_inactive = self.constraint_config['max_inactive_joints']
            
            low_activity_joints = [k for k, v in joint_activity.items() 
                                  if v < min_activity]
            
            if len(low_activity_joints) > max_inactive:
                joints_str = ', '.join(low_activity_joints)
                return False, f"Too many inactive joints: {len(low_activity_joints)}/{len(joint_activity)} ({joints_str})"
        
        # Validate symmetry (if applicable for this environment)
        if self.constraint_config.get('check_symmetry', False):
            min_symmetry = self.constraint_config['min_symmetry']
            if metrics['symmetry_score'] < min_symmetry:
                return False, f"Poor symmetry: {metrics['symmetry_score']:.3f} < {min_symmetry} (target: coordinated movement)"
        
        return True, ""
    
    def __del__(self):
        # DEBUG: NO deletar temp_dir para inspecao
        print(f"[DEBUG] temp_dir preservado: {self.temp_dir}")
        # if hasattr(self, 'temp_dir') and os.path.exists(self.temp_dir):
        #     try:
        #         shutil.rmtree(self.temp_dir)
        #     except:
        #         pass
    
    def execute_policy(self, policy_code: str, record_video: bool = False, 
                      video_name: str = None, max_retries: int = 3, 
                      generation_number: int = 0) -> Tuple[bool, Optional[Dict], Optional[str]]:
        # DEBUG: Print do codigo gerado
        print(f"\n[CODE_DEBUG] ===== C GERADO =====")
        print(policy_code[:500])  # Primeiras 500 chars
        print(f"[CODE_DEBUG] ===== FIM (primeiros 500 chars) =====\n")
        
        last_error = None
        
        for attempt in range(max_retries):
            try:
                success, results, error = self._execute_single_attempt(
                    policy_code, record_video, video_name, generation_number
                )
                
                if success:
                    return True, results, None
                else:
                    last_error = error
                    if attempt < max_retries - 1:
                        time.sleep(0.1 * (attempt + 1))
                        
            except Exception as e:
                last_error = f"Exception during execution: {str(e)}"
                if attempt < max_retries - 1:
                    time.sleep(0.1 * (attempt + 1))
        
        return False, None, last_error
    
    def _execute_single_attempt(self, policy_code: str, record_video: bool, 
                               video_name: str, generation_number: int = 0) -> Tuple[bool, Optional[Dict], Optional[str]]:
        timestamp = str(time.time()).replace('.', '_')
        policy_file = os.path.join(self.temp_dir, f'policy_{timestamp}.py')
        model_file = os.path.join(self.temp_dir, f'Model_{timestamp}.py')
        
        try:
            with open(policy_file, 'w') as f:
                f.write(policy_code.strip())
            
            # Validate syntax of generated policy
            try:
                with open(policy_file, 'r') as f:
                    compile(f.read(), policy_file, 'exec')
                print(f"[DEBUG] Syntax validation passed")
            except SyntaxError as e:
                print(f"[DEBUG] Syntax error detected: {e}")
                return False, None, f"Syntax error in generated policy: {e}"
            
            # Validate action type compliance (discrete vs continuous)
            is_valid, error_msg = validate_action_type_compliance(
                policy_code, 
                self.is_discrete,
                self.env_name
            )
            if not is_valid:
                print(f"[ACTION TYPE VALIDATOR] Policy rejected: {error_msg}")
                return False, None, error_msg
            else:
                action_type = "discrete" if self.is_discrete else "continuous"
                print(f"[ACTION TYPE VALIDATOR] Policy validated for {action_type} action space")
            
            print(f"[DEBUG] Creating model template...")
            try:
                model_code = self._get_model_template(record_video, policy_module_name=f'policy_{timestamp}')
                print(f"[DEBUG] Model template created, length: {len(model_code)} chars")
            except Exception as e:
                print(f"[DEBUG] ERROR creating model template: {e}")
                import traceback
                traceback.print_exc()
                return False, None, f"Error creating model template: {e}"
            
            # CRITICAL: Replace VIDEO_PATH if recording video
            if record_video and video_name:
                video_path = os.path.abspath(os.path.join(self.video_dir, f'{video_name}.mp4'))
                os.makedirs(os.path.dirname(video_path), exist_ok=True)
                # Use repr() para criar raw string no Windows
                video_path_repr = repr(video_path)
                model_code = model_code.replace('"{VIDEO_PATH}"', video_path_repr)
                print(f"[DEBUG] Video path replaced: {video_path}")
            
            print(f"[DEBUG] Saving Model to: {model_file}")
            with open(model_file, 'w') as f:
                f.write(model_code)
            print(f"[DEBUG] Model saved successfully")
            
            # DEBUG: Salvar copia do Model em local permanente
            debug_model_path = os.path.join('outputs', 'debug_model_last.py')
            with open(debug_model_path, 'w') as f:
                f.write(model_code)
            print(f"[DEBUG] Model copy saved to: {debug_model_path}")
            
            result = subprocess.run(
                [sys.executable, model_file],
                cwd=self.temp_dir,
                capture_output=True,
                text=True,
                timeout=config.EXECUTION_TIMEOUT
            )
            
            if result.returncode != 0:
                error_msg = result.stderr or "Unknown execution error"
                
                # DEBUG: Salvar codigo que deu erro
                error_code_file = os.path.join(self.temp_dir, f'error_policy_{timestamp}.py')
                with open(error_code_file, 'w') as f:
                    f.write(policy_code)
                print(f"[DEBUG] Codigo com erro salvo em: {error_code_file}")
                
                return False, None, error_msg
            
            output = result.stdout
            
            # Check if video was saved
            if record_video and "VIDEO_SAVED:" in output:
                for line in output.split('\n'):
                    if 'VIDEO_SAVED:' in line:
                        saved_path = line.split('VIDEO_SAVED:')[1].strip()
                        print(f"    [VIDEO] Video recorded: {os.path.basename(saved_path)}")
            
            results = self._parse_output(output)
            
            if results is None:
                return False, None, f"Could not parse results from output: {output[:200]}"
            
            if not self._validate_results(results):
                return False, None, f"Invalid results structure: {results}"
            
            # Calculate objective metrics if data is available
            if 'metrics_data' in results and results['metrics_data']:
                try:
                    metrics = self.metrics_calculator.calculate_metrics(results['metrics_data'])
                    results['metrics'] = metrics
                    
                    # Validate policy quality (if constraints enabled and after warm-up)
                    is_valid, rejection_reason = self._validate_policy_quality(metrics, generation_number)
                    if not is_valid:
                        print(f"[POLICY REJECTED - Gen {generation_number}] {rejection_reason}")
                        results['avg'] = -float('inf')
                        results['best'] = -float('inf')
                        results['rejected'] = True
                        results['rejection_reason'] = rejection_reason
                    else:
                        results['rejected'] = False
                        
                except Exception as e:
                    results['metrics'] = None
                    results['rejected'] = False
            
            if record_video and video_name:
                visual_feedback = self._analyze_recorded_video(results, video_name)
                results['visual_feedback'] = visual_feedback
            
            return True, results, None
            
        except subprocess.TimeoutExpired:
            return False, None, f"Execution timeout ({config.EXECUTION_TIMEOUT}s)"
        except Exception as e:
            return False, None, f"Execution error: {str(e)}"
        finally:
            # DEBUG: NO deletar arquivos para inspecao
            print(f"[DEBUG] Arquivos temporarios preservados em: {self.temp_dir}")
            print(f"[DEBUG] policy_file: {policy_file}")
            print(f"[DEBUG] model_file: {model_file}")

    def _get_model_template(self, record_video: bool = False, policy_module_name: str = 'policy') -> str:
        """
        Generate model template for policy execution.
        Supports discrete and continuous action spaces.
        Records video when record_video=True.
        VIDEO_ANALYSIS_MODE controls which episode is recorded:
          - "last_only": records only the last episode
          - "median": records the episode with median reward (most representative)
          - "all": records all episodes
          - "every_n": records every N episodes
        """
        
        # Get video mode from config BEFORE using it in f-strings
        video_mode = config.VIDEO_ANALYSIS_MODE
        render_mode = "'rgb_array'" if record_video else "None"
        
        # Video code blocks (conditional)
        video_imports = ""
        video_init = ""
        video_capture = ""
        video_save_after_loop = ""
        
        if record_video:
            video_imports = """
import cv2
"""
            video_init = """
        frames = []
"""
            video_capture = """
                # Capture frame if recording
                if recording:
                    frame = env.render()
                    if frame is not None:
                        frames.append(frame)
                        if len(frames) == 1:
                            print(f"[VIDEO_DEBUG] First frame captured! Shape: {frame.shape}")
"""
            # For non-median modes, save video after the main loop
            video_save_after_loop = f"""
        # Save video (for non-median modes)
        video_mode_check = "{video_mode}"
        if video_mode_check == "median":
            # Median mode: video will be saved after re-executing median episode
            print("[VIDEO_DEBUG] Median mode: skipping video save here, will record median episode below")
        elif record_video and len(frames) > 0:
            try:
                video_path = "{{VIDEO_PATH}}"
                print(f"[VIDEO_DEBUG] video_path={{video_path}}")
                
                target_width = {config.VIDEO_WIDTH}
                target_height = {config.VIDEO_HEIGHT}
                
                resized_frames = []
                for frame in frames:
                    resized_frame = cv2.resize(frame, (target_width, target_height))
                    frame_bgr = cv2.cvtColor(resized_frame, cv2.COLOR_RGB2BGR)
                    resized_frames.append(frame_bgr)
                
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(video_path, fourcc, 10, (target_width, target_height))
                
                if not out.isOpened():
                    print(f"[VIDEO_ERROR] VideoWriter failed to open!")
                else:
                    for frame_bgr in resized_frames:
                        out.write(frame_bgr)
                    out.release()
                    
                    if os.path.exists(video_path):
                        size = os.path.getsize(video_path)
                        print(f"[VIDEO_DEBUG] File exists! Size: {{size}} bytes")
                        print(f"VIDEO_SAVED: {{video_path}}")
                    else:
                        print(f"[VIDEO_ERROR] File does not exist after release()!")
            except Exception as e:
                print(f"VIDEO_ERROR: {{str(e)}}")
                import traceback
                traceback.print_exc()
        elif record_video and len(frames) == 0 and video_mode_check != "median":
            print(f"[VIDEO_ERROR] No frames captured! record_video=True but len(frames)=0")
"""
        
        return f"""#!/usr/bin/env python3
# CRITICAL: Configure MUJOCO_GL BEFORE any imports
import os
os.environ['MUJOCO_GL'] = 'egl'

# Now import gymnasium
import gymnasium as gym
import numpy as np
from {policy_module_name} import Policy{video_imports}

def main():
    try:
        record_video = {record_video}
        video_mode = "{video_mode}"
        
        env = gym.make('{self.env_name}', render_mode={render_mode})
        
        # Support for discrete and continuous
        obs_dim = env.observation_space.shape[0] if hasattr(env.observation_space, 'shape') else 0
        if hasattr(env.action_space, 'n'):
            action_dim = env.action_space.n  # Discrete
        else:
            action_dim = env.action_space.shape[0]  # Continuous
        
        policy = Policy(obs_dim, action_dim)
        episodes = {config.EPISODES_PER_EVAL}
        rewards = []
{video_init}
        best_episode_data = {{
            'observations': [],
            'rewards': [],
            'x_positions': []
        }}
        best_reward_so_far = -float('inf')
        
        for ep in range(episodes):
            state, info = env.reset(seed=42 + ep)  # Reproducible seed: fixed base (42) + episode number
            ep_reward = 0
            done = False
            steps = 0
            max_steps = 1000
            
            episode_observations = []
            episode_rewards = []
            episode_x_positions = []
            
            # Determine if we should record this episode
            # - "last_only": record only the last episode
            # - "median": do NOT record here, will re-execute median episode after loop
            # - "all": record all episodes
            if video_mode == "last_only":
                recording = (record_video and ep == episodes - 1)
            elif video_mode == "median":
                recording = False  # Will record after finding median
            else:
                recording = record_video
            
            if recording:
                print(f"[VIDEO_DEBUG] Recording episode {{ep}} (mode: {{video_mode}})")
            
            while not done and steps < max_steps:
                episode_observations.append(state.copy())
{video_capture}
                action = policy(state)
                
                # Support for discrete and continuous
                if hasattr(env.action_space, 'n'):
                    action = int(action) if not isinstance(action, (int, np.integer)) else action
                    action = max(0, min(action, env.action_space.n - 1))
                else:
                    if not isinstance(action, np.ndarray):
                        action = np.array([action])
                    action = np.clip(action, env.action_space.low, env.action_space.high)
                
                next_state, reward, terminated, truncated, info = env.step(action)
                
                episode_rewards.append(float(reward))
                if 'x_position' in info:
                    episode_x_positions.append(float(info['x_position']))
                
                done = terminated or truncated
                ep_reward += reward
                state = next_state
                steps += 1
            
            rewards.append(float(ep_reward))
            
            if ep_reward > best_reward_so_far:
                best_reward_so_far = ep_reward
                best_episode_data['observations'] = [obs.tolist() for obs in episode_observations]
                best_episode_data['rewards'] = episode_rewards
                best_episode_data['x_positions'] = episode_x_positions
{video_save_after_loop}
        
        # MEDIAN MODE: Re-execute median reward episode with video recording
        if record_video and video_mode == "median":
            # Find episode with median reward
            sorted_rewards_with_idx = sorted(enumerate(rewards), key=lambda x: x[1])
            median_idx = sorted_rewards_with_idx[len(sorted_rewards_with_idx) // 2][0]
            median_reward = rewards[median_idx]
            
            print(f"[MEDIAN MODE] Re-executing episode {{median_idx}} (reward={{median_reward:.2f}}, median of {{len(rewards)}} episodes)")
            
            # Re-execute median episode WITH video recording
            state, info = env.reset(seed=42 + median_idx)  # Use same seed for reproducibility
            ep_reward = 0
            done = False
            steps = 0
            max_steps = 1000
            frames = []  # Reset frames for median episode
            
            while not done and steps < max_steps:
                # Capture frame
                frame = env.render()
                if frame is not None:
                    frames.append(frame)
                
                action = policy(state)
                
                # Support for discrete and continuous
                if hasattr(env.action_space, 'n'):
                    action = int(action) if not isinstance(action, (int, np.integer)) else action
                    action = max(0, min(action, env.action_space.n - 1))
                else:
                    if not isinstance(action, np.ndarray):
                        action = np.array([action])
                    action = np.clip(action, env.action_space.low, env.action_space.high)
                
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                ep_reward += reward
                state = next_state
                steps += 1
            
            print(f"[MEDIAN MODE] Median episode re-executed: reward={{ep_reward:.2f}}, frames={{len(frames)}}")
            
            # Save video of median episode (INSIDE the if block - FIXED INDENTATION)
            print(f"[VIDEO_DEBUG] Saving median episode video, frames={{len(frames)}}")
            if len(frames) > 0:
                try:
                    video_path = "{{VIDEO_PATH}}"
                    print(f"[VIDEO_DEBUG] video_path={{video_path}}")
                    
                    target_width = {config.VIDEO_WIDTH}
                    target_height = {config.VIDEO_HEIGHT}
                    
                    resized_frames = []
                    for frame in frames:
                        resized_frame = cv2.resize(frame, (target_width, target_height))
                        frame_bgr = cv2.cvtColor(resized_frame, cv2.COLOR_RGB2BGR)
                        resized_frames.append(frame_bgr)
                    
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    out = cv2.VideoWriter(video_path, fourcc, 10, (target_width, target_height))
                    
                    if not out.isOpened():
                        print(f"[VIDEO_ERROR] VideoWriter failed to open!")
                    else:
                        for frame_bgr in resized_frames:
                            out.write(frame_bgr)
                        out.release()
                        
                        if os.path.exists(video_path):
                            size = os.path.getsize(video_path)
                            print(f"[VIDEO_DEBUG] File exists! Size: {{size}} bytes")
                            print(f"VIDEO_SAVED: {{video_path}}")
                        else:
                            print(f"[VIDEO_ERROR] File does not exist after release()!")
                except Exception as e:
                    print(f"VIDEO_ERROR: {{str(e)}}")
                    import traceback
                    traceback.print_exc()
            else:
                print(f"[VIDEO_ERROR] No frames captured in median episode!")
        
        env.close()
        
        # Use MEDIAN instead of MEAN as requested by advisor
        # With EPISODES_PER_EVAL=21, median will be the 11th value when sorted
        avg_reward = float(np.median(rewards))
        best_reward = float(max(rewards))
        
        return {{
            'avg': avg_reward, 
            'best': best_reward, 
            'episode_rewards': rewards,
            'metrics_data': best_episode_data
        }}
    
    except Exception as e:
        print(f"ERROR_IN_EXECUTION: {{str(e)}}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    result = main()
    if result is not None:
        print(f"RESULTS: {{result}}")
    else:
        print("RESULTS: None")
"""
    
    def _parse_output(self, output: str) -> Optional[Dict]:
        try:
            if 'RESULTS:' not in output:
                return None
            
            results_line = [line for line in output.split('\n') if 'RESULTS:' in line]
            if not results_line:
                return None
            
            results_str = results_line[0].split('RESULTS:')[1].strip()
            
            if results_str == 'None':
                return None
            
            results = ast.literal_eval(results_str)
            return results
            
        except Exception as e:
            return None
    
    def _validate_results(self, results: Dict) -> bool:
        if not isinstance(results, dict):
            return False
        
        required_keys = ['avg', 'best', 'episode_rewards']
        if not all(key in results for key in required_keys):
            return False
        
        if not isinstance(results['episode_rewards'], list):
            return False
        
        if len(results['episode_rewards']) == 0:
            return False
        
        return True
    
    def _analyze_recorded_video(self, results: Dict, video_name: str) -> str:
        try:
            feedback = self.video_analyzer.analyze_performance(
                results['avg'],
                results['best'],
                results['episode_rewards'],
                video_name
            )
            return feedback
        except Exception as e:
            return f"Could not analyze video: {str(e)}"
    
    def record_best_episode(self, policy_code: str, video_name: str) -> Tuple[Dict, str]:
        """
        Execute policy and record video using SUBPROCESS to avoid threading deadlocks
        Supports discrete + continuous action spaces
        
        Args:
            policy_code: Policy code to execute
            video_name: Name for the video file
            
        Returns:
            Tuple of (results_dict, video_path)
        """
        timestamp = str(time.time()).replace('.', '_')
        policy_file = os.path.join(self.temp_dir, f'policy_{timestamp}.py')
        recorder_file = os.path.join(self.temp_dir, f'recorder_{timestamp}.py')
        
        # Create absolute video path
        video_path = os.path.abspath(os.path.join(self.video_dir, f'{video_name}.mp4'))
        os.makedirs(os.path.dirname(video_path), exist_ok=True)
        
        try:
            # Write policy code
            with open(policy_file, 'w') as f:
                f.write(policy_code.strip())
            
            # Create video recorder script (runs in separate process)
            recorder_code = f"""#!/usr/bin/env python3
import os
os.environ['MUJOCO_GL'] = 'egl'

import sys
sys.path.insert(0, '{os.path.dirname(os.path.abspath(__file__))}')

import gymnasium as gym
import numpy as np
import cv2
from policy_{timestamp} import Policy

def record_video():
    env = gym.make('{self.env_name}', render_mode='rgb_array')
    obs_dim = env.observation_space.shape[0]
    
    # Handle both discrete and continuous action spaces
    if hasattr(env.action_space, 'n'):
        action_dim = env.action_space.n  # Discrete
    else:
        action_dim = env.action_space.shape[0]  # Continuous
    
    policy = Policy(obs_dim, action_dim)
    
    # Run episodes and collect data
    episodes = {config.EPISODES_PER_EVAL}
    all_rewards = []
    
    for ep in range(episodes):
        state, _ = env.reset(seed=42 + ep)  # Reproducible seed: fixed base (42) + episode number
        ep_reward = 0
        done = False
        steps = 0
        max_steps = 1000
        
        while not done and steps < max_steps:
            action = policy(state)
            
            # Handle both discrete and continuous actions
            if hasattr(env.action_space, 'n'):
                action = int(action) if not isinstance(action, (int, np.integer)) else action
                action = max(0, min(action, env.action_space.n - 1))
            else:
                action = np.clip(action, env.action_space.low, env.action_space.high)
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ep_reward += reward
            state = next_state
            steps += 1
        
        all_rewards.append(float(ep_reward))
    
    # Use MEDIAN instead of MEAN as requested by advisor
    # With EPISODES_PER_EVAL=21, median will be the 11th value when sorted
    avg_reward = float(np.median(all_rewards))
    best_reward = float(max(all_rewards))
    
    # Find median episode index for video recording
    sorted_rewards_with_idx = sorted(enumerate(all_rewards), key=lambda x: x[1])
    median_idx = sorted_rewards_with_idx[len(sorted_rewards_with_idx) // 2][0]
    median_reward = all_rewards[median_idx]
    
    # Now record video of MEDIAN episode (most representative behavior)
    frames = []
    state, _ = env.reset(seed=42 + median_idx)  # Use same seed as median episode
    done = False
    steps = 0
    max_steps = 500  # Shorter for video
    
    while not done and steps < max_steps:
        action = policy(state)
        
        # Handle both discrete and continuous actions
        if hasattr(env.action_space, 'n'):
            action = int(action) if not isinstance(action, (int, np.integer)) else action
            action = max(0, min(action, env.action_space.n - 1))
        else:
            action = np.clip(action, env.action_space.low, env.action_space.high)
        
        if steps % 3 == 0:  # Capture every 3rd frame
            frame = env.render()
            if frame is not None:
                frames.append(frame)
        
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        state = next_state
        steps += 1
    
    env.close()
    
    # Save video - use absolute path passed from parent
    video_save_path = '{{video_path}}'
    if frames:
        target_width = {{video_width}}
        target_height = {{video_height}}
        
        resized_frames = []
        for frame in frames:
            resized_frame = cv2.resize(frame, (target_width, target_height))
            frame_bgr = cv2.cvtColor(resized_frame, cv2.COLOR_RGB2BGR)
            resized_frames.append(frame_bgr)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_save_path, fourcc, 10, (target_width, target_height))
        for frame_bgr in resized_frames:
            out.write(frame_bgr)
        out.release()
        print(f"DEBUG: Video saved to {{video_save_path}}, frames={{len(frames)}}, size={{target_width}}x{{target_height}}")
    else:
        print("DEBUG: No frames captured!")
    
    # Print results for parent process
    print(f"VIDEO_RECORDED: {{video_save_path}}")
    print(f"AVG_REWARD: {{avg_reward}}")
    print(f"BEST_REWARD: {{best_reward}}")
    print(f"ALL_REWARDS: {{all_rewards}}")

if __name__ == "__main__":
    try:
        record_video()
    except Exception as e:
        print(f"ERROR_IN_RECORDER: {{str(e)}}")
        import traceback
        traceback.print_exc()
"""
            
            # Replace placeholders with actual values
            recorder_code = recorder_code.replace('{video_path}', video_path)
            recorder_code = recorder_code.replace('{video_width}', str(config.VIDEO_WIDTH))
            recorder_code = recorder_code.replace('{video_height}', str(config.VIDEO_HEIGHT))
            recorder_code = recorder_code.replace('video_save_path', f"'{video_path}'")
            
            with open(recorder_file, 'w') as f:
                f.write(recorder_code)
            
            # Run recorder in subprocess
            result = subprocess.run(
                [sys.executable, recorder_file],
                cwd=self.temp_dir,
                capture_output=True,
                text=True,
                timeout=config.EXECUTION_TIMEOUT
            )
            
            # Parse output
            output = result.stdout
            
            if "ERROR_IN_RECORDER:" in output:
                error_msg = output.split("ERROR_IN_RECORDER:")[1].strip().split('\n')[0]
                raise Exception(f"Recorder error: {error_msg}")
            
            if not os.path.exists(video_path):
                raise Exception(f"Video file not created: {video_path}\nRecorder output:\n{output}")
            
            # Parse results
            results = {}
            for line in output.split('\n'):
                if 'AVG_REWARD:' in line:
                    results['avg'] = float(line.split('AVG_REWARD:')[1].strip())
                elif 'BEST_REWARD:' in line:
                    results['best'] = float(line.split('BEST_REWARD:')[1].strip())
                elif 'ALL_REWARDS:' in line:
                    rewards_str = line.split('ALL_REWARDS:')[1].strip()
                    results['episode_rewards'] = ast.literal_eval(rewards_str)
            
            # Analyze video with LLM if enabled
            if config.VIDEO_ANALYSIS_BY_LLM:
                visual_feedback = self.video_analyzer.analyze_performance(
                    results['avg'],
                    results['best'],
                    results['episode_rewards'],
                    video_name
                )
                results['visual_feedback'] = visual_feedback
            
            return results, video_path
            
        except subprocess.TimeoutExpired:
            raise Exception(f"Video recording timeout after {config.EXECUTION_TIMEOUT}s")
        except Exception as e:
            raise Exception(f"Failed to record video: {str(e)}")
        finally:
            # Clean up temp files
            try:
                if os.path.exists(policy_file):
                    os.remove(policy_file)
                if os.path.exists(recorder_file):
                    os.remove(recorder_file)
            except:
                pass
