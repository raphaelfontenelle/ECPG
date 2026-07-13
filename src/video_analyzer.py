"""
Video Analyzer - Records and analyzes policy execution videos
ENHANCED VERSION with detailed state tracking
FIXED: Import opengl_config BEFORE gymnasium for software rendering
FIXED: Reconfigure rendering based on environment type (MuJoCo vs Box2D)
"""

# CRITICAL: Import opengl_config BEFORE gymnasium to enable software rendering
import opengl_config

import os
import numpy as np
import gymnasium as gym
from typing import Dict, List, Optional, Tuple
import cv2
from PIL import Image
import config


class VideoAnalyzer:
    def __init__(self, env_name: str, output_dir: str):
        """
        Initialize video analyzer
        
        Args:
            env_name: Gymnasium environment name
            output_dir: Directory to save videos
        """
        self.env_name = env_name
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # CRITICAL: Reconfigure rendering based on environment type
        # This ensures Box2D environments don't get MuJoCo configuration
        opengl_config.configure_rendering(env_name)
    
    def record_episode(self, policy, episode_num: int, video_name: str) -> Tuple[float, str, List[np.ndarray], List[np.ndarray]]:
        """
        Record a single episode with video AND state tracking
        
        Args:
            policy: Policy to execute
            episode_num: Episode number
            video_name: Name for the video file
            
        Returns:
            Tuple of (episode_reward, video_path, frames, states)
        """
        # Create environment with rendering
        env = gym.make(self.env_name, render_mode='rgb_array')
        
        frames = []
        states = []  # NOVO: Track estados!
        state, _ = env.reset()
        episode_reward = 0
        done = False
        step_count = 0
        max_steps = 500  # Limit to avoid very long videos
        
        print(f"[VIDEO DEBUG] Starting episode, max_steps={max_steps}", flush=True)
        
        
        while not done and step_count < max_steps:
            # Get action from policy
            if step_count == 0:
                print("[VIDEO DEBUG] Getting first action from policy...", flush=True)
            action = policy(state)
            if step_count == 0:
                print(f"[VIDEO DEBUG] Got action: {action[:3]}...", flush=True)
            
            # Store current state
            states.append(state.copy())
            
            # Step environment
            if step_count == 0:
                print("[VIDEO DEBUG] Stepping environment...", flush=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            if step_count == 0:
                print(f"[VIDEO DEBUG] Step done, reward={reward:.2f}", flush=True)
            done = terminated or truncated
            episode_reward += reward
            state = next_state
            
            # Capture frame (only every 3rd step to speed up)
            if step_count == 0:
                print("[VIDEO DEBUG] Rendering frame...", flush=True)
            if step_count % 3 == 0:
                frame = env.render()
                if frame is not None:
                    frames.append(frame)
                if step_count == 0:
                    print(f"[VIDEO DEBUG] Frame captured, shape={frame.shape if frame is not None else None}", flush=True)
            
            step_count += 1
            
            # Debug every 100 steps
            if step_count % 100 == 0:
                print(f"[VIDEO DEBUG] Step {step_count}/{max_steps}, frames={len(frames)}", flush=True)
        
        print(f"[VIDEO DEBUG] Episode done! Steps={step_count}, frames={len(frames)}, reward={episode_reward:.2f}", flush=True)
        env.close()
        print(f"[VIDEO DEBUG] Saving video...", flush=True)
        # Save video
        video_path = os.path.join(self.output_dir, f"{video_name}.mp4")
        self._save_video(frames, video_path)
        
        return episode_reward, video_path, frames, states
    
    def _save_video(self, frames: List[np.ndarray], video_path: str, fps: int = 10):
        """
        Save frames as video file
        
        Args:
            frames: List of frame arrays
            video_path: Path to save video
            fps: Frames per second
        """
        if not frames:
            return
        
        # Get frame dimensions and resize to configured size
        original_height, original_width = frames[0].shape[:2]
        
        # Use configured video dimensions
        target_width = config.VIDEO_WIDTH
        target_height = config.VIDEO_HEIGHT
        
        # Resize all frames to target dimensions
        resized_frames = []
        for frame in frames:
            resized_frame = cv2.resize(frame, (target_width, target_height))
            resized_frames.append(resized_frame)
        
        # Create video writer with configured dimensions
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_path, fourcc, fps, (target_width, target_height))
        
        # Write frames
        for frame in resized_frames:
            # Convert RGB to BGR for OpenCV
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            out.write(frame_bgr)
        
        out.release()
    
    def extract_keyframes(self, frames: List[np.ndarray], num_keyframes: int = 5) -> List[np.ndarray]:
        """
        Extract evenly-spaced keyframes from video
        
        Args:
            frames: List of all frames
            num_keyframes: Number of keyframes to extract
            
        Returns:
            List of keyframe arrays
        """
        if not frames or len(frames) < num_keyframes:
            return frames
        
        indices = np.linspace(0, len(frames) - 1, num_keyframes, dtype=int)
        keyframes = [frames[i] for i in indices]
        
        return keyframes
    
    def save_keyframes(self, keyframes: List[np.ndarray], base_name: str) -> List[str]:
        """
        Save keyframes as images
        
        Args:
            keyframes: List of keyframe arrays
            base_name: Base name for saved images
            
        Returns:
            List of saved image paths
        """
        image_paths = []
        
        for idx, frame in enumerate(keyframes):
            image_path = os.path.join(self.output_dir, f"{base_name}_frame{idx}.png")
            image = Image.fromarray(frame)
            image.save(image_path)
            image_paths.append(image_path)
        
        return image_paths
    
    def analyze_trajectory_detailed(self, states: List[np.ndarray], env_name: str) -> Dict:
        """
        Detailed trajectory analysis from states
        
        Args:
            states: List of state arrays
            env_name: Environment name
            
        Returns:
            Dict with detailed trajectory analysis
        """
        if not states:
            return {}
        
        states_array = np.array(states)
        
        # Environment-specific analysis
        if 'LunarLander' in env_name:
            return self._analyze_lunarlander_detailed(states_array)
        elif 'Reacher' in env_name:
            return self._analyze_reacher_detailed(states_array)
        elif 'CartPole' in env_name:
            return self._analyze_cartpole_detailed(states_array)
        elif 'MountainCar' in env_name:
            return self._analyze_mountaincar_detailed(states_array)
        else:
            return self._analyze_generic_detailed(states_array)
    
    def _analyze_lunarlander_detailed(self, states: np.ndarray) -> Dict:
        """Detailed LunarLander analysis"""
        # LunarLander state: [x, y, vx, vy, angle, angular_velocity, left_leg_contact, right_leg_contact]
        x_positions = states[:, 0]
        y_positions = states[:, 1]
        x_velocities = states[:, 2]
        y_velocities = states[:, 3]
        angles = states[:, 4]
        
        description = []
        description.append(f"LANDING APPROACH:")
        description.append(f"  - Starting height: {y_positions[0]:.2f}")
        description.append(f"  - Final height: {y_positions[-1]:.2f}")
        description.append(f"  - Horizontal drift: {abs(x_positions[-1]):.2f}")
        
        description.append(f"\nDESCENT CONTROL:")
        description.append(f"  - Max vertical velocity: {np.max(np.abs(y_velocities)):.2f}")
        description.append(f"  - Final vertical velocity: {abs(y_velocities[-1]):.2f}")
        description.append(f"  - Average angle deviation: {np.mean(np.abs(angles)):.2f} rad")
        
        # Check landing quality
        final_y_vel = abs(y_velocities[-1])
        final_angle = abs(angles[-1])
        
        if final_y_vel < 0.5 and final_angle < 0.3:
            description.append(f"\n SOFT LANDING: Controlled descent with good orientation")
        elif final_y_vel < 1.0:
            description.append(f"\n~ MODERATE LANDING: Could be softer")
        else:
            description.append(f"\n HARD LANDING: High velocity impact")
        
        return {
            'trajectory_description': '\n'.join(description),
            'state_statistics': {
                'final_height': float(y_positions[-1]),
                'final_horizontal_position': float(x_positions[-1]),
                'final_vertical_velocity': float(y_velocities[-1]),
                'final_angle': float(angles[-1]),
                'max_vertical_velocity': float(np.max(np.abs(y_velocities)))
            }
        }
    
    def _analyze_reacher_detailed(self, states: np.ndarray) -> Dict:
        """Detailed Reacher analysis"""
        # Reacher has 11-dim state space
        cos_theta1 = states[:, 0]
        sin_theta1 = states[:, 1]
        cos_theta2 = states[:, 2]
        sin_theta2 = states[:, 3]
        target_x = states[:, 4]
        target_y = states[:, 5]
        
        # Calculate angles
        theta1 = np.arctan2(sin_theta1, cos_theta1)
        theta2 = np.arctan2(sin_theta2, cos_theta2)
        
        description = []
        description.append(f"ARM MOVEMENT:")
        description.append(f"  - Joint 1 range: {np.degrees(np.min(theta1)):.1f}° to {np.degrees(np.max(theta1)):.1f}°")
        description.append(f"  - Joint 2 range: {np.degrees(np.min(theta2)):.1f}° to {np.degrees(np.max(theta2)):.1f}°")
        
        description.append(f"\nTARGET TRACKING:")
        description.append(f"  - Target position: ({target_x[0]:.3f}, {target_y[0]:.3f})")
        
        # Estimate end-effector positions (simplified)
        # This is approximate - actual FK would need link lengths
        ee_x = cos_theta1 + np.cos(theta1 + theta2)
        ee_y = sin_theta1 + np.sin(theta1 + theta2)
        
        distances = np.sqrt((ee_x - target_x)**2 + (ee_y - target_y)**2)
        
        description.append(f"  - Initial distance: {distances[0]:.3f}")
        description.append(f"  - Final distance: {distances[-1]:.3f}")
        description.append(f"  - Minimum distance: {np.min(distances):.3f}")
        
        if distances[-1] < 0.05:
            description.append(f"\n SUCCESS: Reached target!")
        elif distances[-1] < 0.1:
            description.append(f"\n~ CLOSE: Near target")
        else:
            description.append(f"\n MISSED: Did not reach target")
        
        return {
            'trajectory_description': '\n'.join(description),
            'state_statistics': {
                'final_distance': float(distances[-1]),
                'min_distance': float(np.min(distances)),
                'initial_distance': float(distances[0])
            }
        }
    
    def _analyze_cartpole_detailed(self, states: np.ndarray) -> Dict:
        """Detailed CartPole analysis"""
        positions = states[:, 0]
        velocities = states[:, 1]
        angles = states[:, 2]
        angular_velocities = states[:, 3]
        
        description = []
        description.append(f"BALANCE PERFORMANCE:")
        description.append(f"  - Episodes lasted: {len(states)} steps")
        description.append(f"  - Cart position range: {np.min(positions):.2f} to {np.max(positions):.2f}")
        
        # Check how upright pole stayed
        upright_threshold = 0.2  # radians (~11 degrees)
        percent_upright = np.sum(np.abs(angles) < upright_threshold) / len(angles) * 100
        
        description.append(f"\nPOLE CONTROL:")
        description.append(f"  - Max angle deviation: {np.degrees(np.max(np.abs(angles))):.1f}°")
        description.append(f"  - Time upright: {percent_upright:.1f}%")
        
        if percent_upright > 90:
            description.append(f"\n EXCELLENT: Maintained balance")
        elif percent_upright > 70:
            description.append(f"\n~ GOOD: Mostly balanced")
        else:
            description.append(f"\n POOR: Struggled to balance")
        
        return {
            'trajectory_description': '\n'.join(description),
            'state_statistics': {
                'avg_angle_deviation': float(np.degrees(np.mean(np.abs(angles)))),
                'max_angle_deviation': float(np.degrees(np.max(np.abs(angles)))),
                'percent_time_upright': float(percent_upright)
            }
        }
    
    def _analyze_mountaincar_detailed(self, states: np.ndarray) -> Dict:
        """Detailed MountainCar analysis"""
        positions = states[:, 0]
        velocities = states[:, 1]
        
        description = []
        description.append(f"CAR TRAJECTORY:")
        description.append(f"  - Position range: {np.min(positions):.3f} to {np.max(positions):.3f}")
        description.append(f"  - Final position: {positions[-1]:.3f}")
        description.append(f"  - Goal position: 0.5")
        
        # Check if goal reached
        reached_goal = np.any(positions >= 0.5)
        
        description.append(f"\nMOMENTUM BUILDING:")
        description.append(f"  - Max velocity achieved: {np.max(np.abs(velocities)):.3f}")
        description.append(f"  - Average velocity: {np.mean(np.abs(velocities)):.3f}")
        
        if reached_goal:
            description.append(f"\n SUCCESS: Reached the goal!")
        else:
            description.append(f"\n FAILED: Did not reach goal (needed more momentum)")
        
        return {
            'trajectory_description': '\n'.join(description),
            'state_statistics': {
                'max_position': float(np.max(positions)),
                'final_position': float(positions[-1]),
                'reached_goal': bool(reached_goal),
                'max_velocity': float(np.max(np.abs(velocities)))
            }
        }
    
    def _analyze_generic_detailed(self, states: np.ndarray) -> Dict:
        """Generic detailed analysis"""
        description = []
        description.append(f"TRAJECTORY ANALYSIS:")
        description.append(f"  - Total steps: {len(states)}")
        description.append(f"  - State dimensions: {states.shape[1]}")
        
        for i in range(min(states.shape[1], 5)):  # Show first 5 dimensions
            description.append(f"  - Dimension {i}: mean={np.mean(states[:, i]):.3f}, std={np.std(states[:, i]):.3f}")
        
        return {
            'trajectory_description': '\n'.join(description),
            'state_statistics': {
                'total_steps': len(states),
                'state_dims': states.shape[1]
            }
        }
    
    def create_visual_feedback(self, video_path: str, keyframe_paths: List[str], 
                              analysis: Dict, rewards: List[float]) -> str:
        """
        Create comprehensive visual feedback description for LLM
        
        Args:
            video_path: Path to saved video
            keyframe_paths: Paths to keyframe images
            analysis: Visual analysis results
            rewards: Episode rewards
            
        Returns:
            Formatted feedback string
        """
        feedback_lines = []
        feedback_lines.append("="*80)
        feedback_lines.append("VISUAL FEEDBACK FROM POLICY EXECUTION")
        feedback_lines.append("="*80)
        feedback_lines.append("")
        feedback_lines.append(f" Video: {video_path}")
        feedback_lines.append(f"  Duration: {analysis.get('total_steps', 0)} steps")
        feedback_lines.append("")
        
        # Trajectory description
        if 'trajectory_description' in analysis:
            feedback_lines.append(analysis['trajectory_description'])
            feedback_lines.append("")
        
        # State statistics
        if 'state_statistics' in analysis:
            feedback_lines.append("STATE STATISTICS:")
            for key, value in analysis['state_statistics'].items():
                if isinstance(value, float):
                    feedback_lines.append(f"  - {key}: {value:.3f}")
                else:
                    feedback_lines.append(f"  - {key}: {value}")
            feedback_lines.append("")
        
        # Performance metrics
        feedback_lines.append("PERFORMANCE METRICS:")
        feedback_lines.append(f"  - Average Reward: {np.mean(rewards):.2f}")
        feedback_lines.append(f"  - Best Reward: {np.max(rewards):.2f}")
        feedback_lines.append(f"  - Worst Reward: {np.min(rewards):.2f}")
        feedback_lines.append(f"  - Reward Std Dev: {np.std(rewards):.2f}")
        feedback_lines.append("")
        
        feedback_lines.append(f"  Key frames extracted: {len(keyframe_paths)} frames")
        feedback_lines.append("="*80)
        feedback_lines.append("")
        
        return "\n".join(feedback_lines)    
    def analyze_performance(self, avg_reward: float, best_reward: float, 
                          episode_rewards: List[float], video_name: str) -> str:
        """
        Analyze performance and create feedback for LLM
        
        Args:
            avg_reward: Average reward across episodes
            best_reward: Best reward achieved
            episode_rewards: List of all episode rewards
            video_name: Name of the recorded video
            
        Returns:
            Formatted feedback string for LLM
        """
        feedback_lines = []
        feedback_lines.append("="*80)
        feedback_lines.append("PERFORMANCE ANALYSIS")
        feedback_lines.append("="*80)
        feedback_lines.append("")
        
        # Video information
        video_path = os.path.join(self.output_dir, f"{video_name}.mp4")
        feedback_lines.append(f"Video recorded: {video_path}")
        feedback_lines.append(f"Episodes analyzed: {len(episode_rewards)}")
        feedback_lines.append("")
        
        # Performance metrics
        feedback_lines.append("PERFORMANCE METRICS:")
        feedback_lines.append(f"  - Average Reward: {avg_reward:.2f}")
        feedback_lines.append(f"  - Best Reward: {best_reward:.2f}")
        feedback_lines.append(f"  - Worst Reward: {min(episode_rewards):.2f}")
        feedback_lines.append(f"  - Reward Std Dev: {np.std(episode_rewards):.2f}")
        feedback_lines.append("")
        
        # Performance assessment
        feedback_lines.append("ASSESSMENT:")
        if avg_reward > 0:
            if avg_reward > best_reward * 0.8:
                feedback_lines.append("  EXCELLENT: Consistent high performance")
            else:
                feedback_lines.append("  GOOD: Positive rewards but inconsistent")
        else:
            if avg_reward > -100:
                feedback_lines.append("  LEARNING: Negative rewards but showing progress")
            else:
                feedback_lines.append("  POOR: Low rewards, needs significant improvement")
        
        # Reward distribution
        feedback_lines.append("")
        feedback_lines.append("REWARD DISTRIBUTION:")
        positive_count = sum(1 for r in episode_rewards if r > 0)
        negative_count = len(episode_rewards) - positive_count
        feedback_lines.append(f"  - Positive episodes: {positive_count}/{len(episode_rewards)}")
        feedback_lines.append(f"  - Negative episodes: {negative_count}/{len(episode_rewards)}")
        
        # Trend analysis
        if len(episode_rewards) >= 3:
            first_half_avg = np.mean(episode_rewards[:len(episode_rewards)//2])
            second_half_avg = np.mean(episode_rewards[len(episode_rewards)//2:])
            improvement = second_half_avg - first_half_avg
            
            feedback_lines.append("")
            feedback_lines.append("TREND ANALYSIS:")
            if improvement > 0:
                feedback_lines.append(f"  IMPROVING: Reward increased by {improvement:.2f}")
            elif improvement < 0:
                feedback_lines.append(f"  DECLINING: Reward decreased by {abs(improvement):.2f}")
            else:
                feedback_lines.append(f"  STABLE: No significant change in performance")
        
        feedback_lines.append("")
        feedback_lines.append("="*80)
        
        return "\n".join(feedback_lines)
