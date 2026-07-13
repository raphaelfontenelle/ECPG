"""
Metrics Calculator - Generic metrics extraction for any Gymnasium environment
Calculates objective performance metrics from episode data

Supports:
- Box2D environments: LunarLander-v3, BipedalWalker-v3
- MuJoCo locomotion: HalfCheetah-v5, Walker2d-v5, Ant-v5, Hopper-v5
- MuJoCo manipulation: Reacher-v5, Pusher-v5
"""

import numpy as np
from typing import Dict, List, Any, Optional
from env_scraper import EnvironmentScraper


class MetricsCalculator:
    """
    Calculates objective metrics from episode data.
    Works generically across all environments by detecting environment type.
    """
    
    # Environment type mappings
    BOX2D_ENVS = ['LunarLander', 'BipedalWalker', 'CarRacing']
    MUJOCO_LOCOMOTION_ENVS = ['HalfCheetah', 'Walker2d', 'Ant', 'Hopper', 'Humanoid', 'Swimmer']
    MUJOCO_MANIPULATION_ENVS = ['Reacher', 'Pusher', 'InvertedPendulum', 'InvertedDoublePendulum']
    
    # Observation indices for Box2D environments
    LUNARLANDER_OBS = {
        'x': 0,           # Horizontal position
        'y': 1,           # Vertical position (height)
        'vx': 2,          # Horizontal velocity
        'vy': 3,          # Vertical velocity
        'angle': 4,       # Angle
        'angular_vel': 5, # Angular velocity
        'leg1': 6,        # Left leg contact
        'leg2': 7         # Right leg contact
    }
    
    BIPEDALWALKER_OBS = {
        'hull_angle': 0,
        'hull_angular_vel': 1,
        'vx': 2,
        'vy': 3,
        # ... joints follow
    }
    
    def __init__(self, env_name: str):
        """
        Initialize calculator with environment-specific configuration
        
        Args:
            env_name: Name of the environment (e.g., 'HalfCheetah-v5', 'LunarLander-v3')
        """
        self.env_name = env_name
        self.env_type = self._detect_env_type()
        
        # Try to get detailed info from scraper for MuJoCo envs
        self.scraper = EnvironmentScraper()
        try:
            self.env_info = self.scraper.get_environment_info(env_name)
        except:
            self.env_info = None
        
        # Parse observation structure based on env type
        self._parse_observation_structure()
        
        print(f"[MetricsCalculator] Initialized for {env_name} (type: {self.env_type})")
    
    def _detect_env_type(self) -> str:
        """Detect environment type from name."""
        base_name = self.env_name.split('-')[0]
        
        if any(env in base_name for env in self.BOX2D_ENVS):
            return 'box2d'
        elif any(env in base_name for env in self.MUJOCO_LOCOMOTION_ENVS):
            return 'mujoco_locomotion'
        elif any(env in base_name for env in self.MUJOCO_MANIPULATION_ENVS):
            return 'mujoco_manipulation'
        else:
            return 'unknown'
    
    def _parse_observation_structure(self):
        """Parse observation space structure based on environment type."""
        
        if self.env_type == 'box2d':
            self._parse_box2d_structure()
        elif self.env_type == 'mujoco_locomotion':
            self._parse_mujoco_locomotion_structure()
        elif self.env_type == 'mujoco_manipulation':
            self._parse_mujoco_manipulation_structure()
        else:
            # Fallback for unknown environments
            self.obs_indices = {}
            self.joint_angle_indices = []
            self.joint_names = []
    
    def _parse_box2d_structure(self):
        """Parse Box2D environment observation structure."""
        base_name = self.env_name.split('-')[0]
        
        if 'LunarLander' in base_name:
            self.obs_indices = self.LUNARLANDER_OBS
        elif 'BipedalWalker' in base_name:
            self.obs_indices = self.BIPEDALWALKER_OBS
        else:
            self.obs_indices = {}
        
        # No joint angles in Box2D (different structure)
        self.joint_angle_indices = []
        self.joint_names = []
    
    def _parse_mujoco_locomotion_structure(self):
        """Parse MuJoCo locomotion environment observation structure."""
        self.obs_indices = {}
        self.joint_angle_indices = []
        self.joint_names = []
        
        # HalfCheetah-v5 specific (17 observations by default)
        # qpos[1:] (8 elements: rootz + 6 joint angles)
        # qvel (9 elements: rootx_vel, rootz_vel, rooty_angular_vel + 6 joint velocities)
        if 'HalfCheetah' in self.env_name:
            self.obs_indices = {
                'rootz': 0,              # z-coordinate of torso (not x, which is excluded)
                'rooty': 1,              # y-rotation of torso
                'bthigh_angle': 2,       # back thigh angle
                'bshin_angle': 3,        # back shin angle
                'bfoot_angle': 4,        # back foot angle
                'fthigh_angle': 5,       # front thigh angle
                'fshin_angle': 6,        # front shin angle
                'ffoot_angle': 7,        # front foot angle
                'rootx_vel': 8,          # x-velocity (forward)
                'rootz_vel': 9,          # z-velocity
                'rooty_vel': 10,         # y-angular velocity
                'bthigh_vel': 11,
                'bshin_vel': 12,
                'bfoot_vel': 13,
                'fthigh_vel': 14,
                'fshin_vel': 15,
                'ffoot_vel': 16
            }
            self.joint_angle_indices = [2, 3, 4, 5, 6, 7]  # 6 joint angles
            self.joint_names = ['bthigh', 'bshin', 'bfoot', 'fthigh', 'fshin', 'ffoot']
        
        elif 'Walker2d' in self.env_name:
            # Walker2d has similar structure
            self.obs_indices = {
                'rootz': 0,
                'rootx_vel': 8 if self._obs_dim() > 8 else 0
            }
            
        elif 'Ant' in self.env_name or 'Hopper' in self.env_name:
            # Use scraper info if available
            self._parse_from_scraper()
        
        else:
            self._parse_from_scraper()
    
    def _parse_mujoco_manipulation_structure(self):
        """Parse MuJoCo manipulation environment observation structure."""
        self.obs_indices = {}
        self.joint_angle_indices = []
        self.joint_names = []
        
        # Try to get from scraper
        self._parse_from_scraper()
    
    def _parse_from_scraper(self):
        """Parse observation structure from env_scraper metadata."""
        if not self.env_info or 'observation_space_detail' not in self.env_info:
            return
        
        obs_detail = self.env_info['observation_space_detail']
        observations = obs_detail.get('observations', [])
        
        # Find key indices
        for obs in observations:
            name = obs.get('name', '').lower()
            obs_desc = obs.get('observation', '').lower()
            unit = obs.get('unit', '').lower()
            idx = obs.get('num', 0)
            
            # Height (rootz)
            if 'rootz' in name or ('z-coordinate' in obs_desc and 'torso' in obs_desc):
                self.obs_indices['rootz'] = idx
            
            # Forward velocity
            if 'velocity' in unit and ('x-coordinate' in obs_desc or 'rootx' in name):
                self.obs_indices['rootx_vel'] = idx
        
        # Find joint angles
        for obs in observations:
            joint = obs.get('joint', '')
            unit = obs.get('unit', '').lower()
            obs_desc = obs.get('observation', '').lower()
            
            if joint == 'hinge' and 'angle' in unit and 'velocity' not in obs_desc:
                self.joint_angle_indices.append(obs['num'])
                self.joint_names.append(obs.get('name', f"joint_{obs['num']}"))
        
        # Fallback to angular velocities if no angles found
        if len(self.joint_angle_indices) == 0:
            for obs in observations:
                joint = obs.get('joint', '')
                unit = obs.get('unit', '').lower()
                
                if joint == 'hinge' and 'angular velocity' in unit:
                    self.joint_angle_indices.append(obs['num'])
                    self.joint_names.append(obs.get('name', f"joint_{obs['num']}"))
    
    def _obs_dim(self) -> int:
        """Get observation dimension from env_info."""
        if self.env_info and 'obs_dims' in self.env_info:
            return self.env_info['obs_dims']
        return 0
    
    def calculate_metrics(self, episode_data: Dict[str, List]) -> Dict[str, Any]:
        """
        Calculate all metrics from collected episode data.
        
        Args:
            episode_data: Dictionary with:
                - 'observations': List of observation arrays
                - 'rewards': List of rewards
                - 'x_positions': List of x-positions (if available in info)
                - 'infos': List of info dicts (optional)
        
        Returns:
            Dictionary with calculated metrics
        """
        observations = np.array(episode_data.get('observations', []))
        rewards = episode_data.get('rewards', [])
        x_positions = episode_data.get('x_positions', [])
        infos = episode_data.get('infos', [])
        
        if len(observations) == 0:
            return self._empty_metrics()
        
        # Route to appropriate calculator based on env type
        if self.env_type == 'box2d':
            return self._calculate_box2d_metrics(observations, rewards, infos)
        elif self.env_type == 'mujoco_locomotion':
            return self._calculate_mujoco_locomotion_metrics(observations, rewards, x_positions, infos)
        elif self.env_type == 'mujoco_manipulation':
            return self._calculate_mujoco_manipulation_metrics(observations, rewards, infos)
        else:
            return self._calculate_generic_metrics(observations, rewards)
    
    def _calculate_box2d_metrics(self, observations: np.ndarray, rewards: List, infos: List) -> Dict[str, Any]:
        """Calculate metrics for Box2D environments (LunarLander, BipedalWalker)."""
        metrics = {}
        
        base_name = self.env_name.split('-')[0]
        
        if 'LunarLander' in base_name:
            # LunarLander specific metrics
            idx = self.obs_indices
            
            # Position metrics
            x_positions = observations[:, idx['x']]
            y_heights = observations[:, idx['y']]
            
            metrics['final_x'] = float(x_positions[-1])
            metrics['final_y'] = float(y_heights[-1])
            metrics['landing_accuracy'] = float(1.0 - min(abs(x_positions[-1]), 1.0))  # 1.0 = perfect center
            
            # Velocity metrics
            vx = observations[:, idx['vx']]
            vy = observations[:, idx['vy']]
            
            metrics['final_vx'] = float(vx[-1])
            metrics['final_vy'] = float(vy[-1])
            metrics['avg_velocity'] = float(np.mean(np.sqrt(vx**2 + vy**2)))
            metrics['max_velocity'] = float(np.max(np.sqrt(vx**2 + vy**2)))
            metrics['landing_speed'] = float(np.sqrt(vx[-1]**2 + vy[-1]**2))
            
            # Angle metrics
            angles = observations[:, idx['angle']]
            metrics['final_angle'] = float(angles[-1])
            metrics['avg_angle'] = float(np.mean(np.abs(angles)))
            metrics['max_angle'] = float(np.max(np.abs(angles)))
            metrics['angle_stability'] = float(1.0 - min(np.std(angles), 1.0))
            
            # Angular velocity
            angular_vel = observations[:, idx['angular_vel']]
            metrics['avg_angular_velocity'] = float(np.mean(np.abs(angular_vel)))
            
            # Leg contact metrics
            leg1 = observations[:, idx['leg1']]
            leg2 = observations[:, idx['leg2']]
            
            # Landing success indicators
            both_legs_contact = np.sum((leg1 > 0.5) & (leg2 > 0.5))
            metrics['both_legs_contact_frames'] = int(both_legs_contact)
            metrics['leg_contact_ratio'] = float(both_legs_contact / len(observations))
            
            # Height metrics (y = height in LunarLander)
            metrics['avg_height'] = float(np.mean(y_heights))
            metrics['min_height'] = float(np.min(y_heights))
            metrics['max_height'] = float(np.max(y_heights))
            
            # Forward displacement (horizontal movement)
            metrics['forward_displacement'] = float(x_positions[-1] - x_positions[0])
            
            # Smoothness of descent
            height_changes = np.diff(y_heights)
            metrics['descent_smoothness'] = float(1.0 - min(np.std(height_changes), 1.0))
            
        else:
            # Generic Box2D metrics
            metrics = self._calculate_generic_metrics(observations, rewards)
        
        # Common reward metrics
        metrics.update(self._calculate_reward_metrics(rewards))
        metrics['episode_length'] = len(observations)
        
        return metrics
    
    def _calculate_mujoco_locomotion_metrics(self, observations: np.ndarray, rewards: List, 
                                              x_positions: List, infos: List) -> Dict[str, Any]:
        """Calculate metrics for MuJoCo locomotion environments (HalfCheetah, Walker2d, etc.)."""
        metrics = {}
        
        # 1. Forward Displacement
        if len(x_positions) > 0:
            metrics['forward_displacement'] = float(x_positions[-1] - x_positions[0])
        elif len(infos) > 0 and 'x_position' in infos[-1]:
            # Try to get from infos
            first_x = infos[0].get('x_position', 0) if len(infos) > 0 else 0
            last_x = infos[-1].get('x_position', 0)
            metrics['forward_displacement'] = float(last_x - first_x)
        else:
            # Estimate from velocity if available
            if 'rootx_vel' in self.obs_indices:
                velocities = observations[:, self.obs_indices['rootx_vel']]
                dt = 0.05  # Default MuJoCo timestep
                metrics['forward_displacement'] = float(np.sum(velocities) * dt)
            else:
                metrics['forward_displacement'] = 0.0
        
        # 2. Velocity Metrics
        if 'rootx_vel' in self.obs_indices:
            velocities = observations[:, self.obs_indices['rootx_vel']]
            metrics['avg_velocity'] = float(np.mean(velocities))
            metrics['max_velocity'] = float(np.max(velocities))
            metrics['min_velocity'] = float(np.min(velocities))
        else:
            metrics['avg_velocity'] = 0.0
            metrics['max_velocity'] = 0.0
            metrics['min_velocity'] = 0.0
        
        # 3. Height Metrics
        if 'rootz' in self.obs_indices:
            z_heights = observations[:, self.obs_indices['rootz']]
            metrics['avg_height'] = float(np.mean(z_heights))
            metrics['min_height'] = float(np.min(z_heights))
            metrics['max_height'] = float(np.max(z_heights))
            metrics['fall_count'] = self._count_falls(z_heights)
            metrics['ground_contact_ratio'] = self._calculate_ground_contact_ratio(z_heights)
        else:
            metrics['avg_height'] = 0.0
            metrics['min_height'] = 0.0
            metrics['max_height'] = 0.0
            metrics['fall_count'] = 0
            metrics['ground_contact_ratio'] = 0.0
        
        # 4. Joint Activity
        metrics['joint_activity'] = {}
        if len(self.joint_angle_indices) > 0:
            for idx, joint_name in zip(self.joint_angle_indices, self.joint_names):
                if idx < observations.shape[1]:
                    joint_values = observations[:, idx]
                    metrics['joint_activity'][joint_name] = float(np.std(joint_values))
        
        # 5. Symmetry Score
        metrics['symmetry_score'] = self._calculate_symmetry(metrics['joint_activity'])
        
        # 6. Reward metrics
        metrics.update(self._calculate_reward_metrics(rewards))
        metrics['episode_length'] = len(observations)
        
        return metrics
    
    def _calculate_mujoco_manipulation_metrics(self, observations: np.ndarray, 
                                                rewards: List, infos: List) -> Dict[str, Any]:
        """Calculate metrics for MuJoCo manipulation environments (Reacher, Pusher)."""
        metrics = {}
        
        # For Reacher: distance to target, joint activity
        # These environments don't have forward displacement
        metrics['forward_displacement'] = 0.0
        metrics['avg_velocity'] = 0.0
        metrics['max_velocity'] = 0.0
        metrics['min_velocity'] = 0.0
        
        # Height not relevant for manipulation
        metrics['avg_height'] = 0.0
        metrics['min_height'] = 0.0
        metrics['max_height'] = 0.0
        metrics['fall_count'] = 0
        metrics['ground_contact_ratio'] = 1.0  # Always "on ground"
        
        # Joint Activity
        metrics['joint_activity'] = {}
        if len(self.joint_angle_indices) > 0:
            for idx, joint_name in zip(self.joint_angle_indices, self.joint_names):
                if idx < observations.shape[1]:
                    joint_values = observations[:, idx]
                    metrics['joint_activity'][joint_name] = float(np.std(joint_values))
        
        # Symmetry Score
        metrics['symmetry_score'] = self._calculate_symmetry(metrics['joint_activity'])
        
        # Distance to target (if available in last observations)
        # Reacher: last 2 obs are fingertip-target vector
        if 'Reacher' in self.env_name and observations.shape[1] >= 2:
            # Last 2 dimensions are typically the distance vector
            dist_x = observations[:, -2]
            dist_y = observations[:, -1]
            distances = np.sqrt(dist_x**2 + dist_y**2)
            metrics['final_distance_to_target'] = float(distances[-1])
            metrics['min_distance_to_target'] = float(np.min(distances))
            metrics['avg_distance_to_target'] = float(np.mean(distances))
        
        # Reward metrics
        metrics.update(self._calculate_reward_metrics(rewards))
        metrics['episode_length'] = len(observations)
        
        return metrics
    
    def _calculate_generic_metrics(self, observations: np.ndarray, rewards: List) -> Dict[str, Any]:
        """Calculate generic metrics when environment type is unknown."""
        metrics = {}
        
        # Basic observation statistics
        metrics['obs_mean'] = float(np.mean(observations))
        metrics['obs_std'] = float(np.std(observations))
        
        # Reward metrics
        metrics.update(self._calculate_reward_metrics(rewards))
        metrics['episode_length'] = len(observations)
        
        # Placeholders for standard fields
        metrics['forward_displacement'] = 0.0
        metrics['avg_velocity'] = 0.0
        metrics['max_velocity'] = 0.0
        metrics['min_velocity'] = 0.0
        metrics['avg_height'] = 0.0
        metrics['min_height'] = 0.0
        metrics['max_height'] = 0.0
        metrics['fall_count'] = 0
        metrics['ground_contact_ratio'] = 0.0
        metrics['joint_activity'] = {}
        metrics['symmetry_score'] = 0.0
        
        return metrics
    
    def _calculate_reward_metrics(self, rewards: List) -> Dict[str, float]:
        """Calculate common reward metrics."""
        if len(rewards) == 0:
            return {
                'total_reward': 0.0,
                'avg_reward_per_step': 0.0,
                'max_reward': 0.0,
                'min_reward': 0.0
            }
        
        return {
            'total_reward': float(np.sum(rewards)),
            'avg_reward_per_step': float(np.mean(rewards)),
            'max_reward': float(np.max(rewards)),
            'min_reward': float(np.min(rewards))
        }
    
    def _calculate_symmetry(self, joint_activity: Dict[str, float]) -> float:
        """Calculate symmetry score by comparing activity of different limbs."""
        if not joint_activity:
            return 1.0
        
        activities = list(joint_activity.values())
        if len(activities) < 2:
            return 1.0
        
        # Simple symmetry: compare variance of activities
        mean_activity = np.mean(activities)
        if mean_activity == 0:
            return 1.0
        
        # Lower variance = more symmetric
        cv = np.std(activities) / mean_activity  # Coefficient of variation
        symmetry = max(0.0, 1.0 - cv)
        
        return float(symmetry)
    
    def _count_falls(self, z_heights: np.ndarray, threshold: float = 0.5) -> int:
        """Count number of falls (height drops below threshold)."""
        fall_count = 0
        was_low = False
        
        for height in z_heights:
            if height < threshold:
                if not was_low:
                    fall_count += 1
                    was_low = True
            else:
                was_low = False
        
        return fall_count
    
    def _calculate_ground_contact_ratio(self, z_heights: np.ndarray) -> float:
        """Calculate percentage of time with proper ground contact."""
        min_healthy_height = 0.7
        max_healthy_height = 1.5
        
        contact_frames = np.sum((z_heights > min_healthy_height) & (z_heights < max_healthy_height))
        return float(contact_frames / len(z_heights))
    
    def _empty_metrics(self) -> Dict[str, Any]:
        """Return empty metrics structure."""
        return {
            'forward_displacement': 0.0,
            'avg_velocity': 0.0,
            'max_velocity': 0.0,
            'min_velocity': 0.0,
            'joint_activity': {},
            'symmetry_score': 0.0,
            'fall_count': 0,
            'min_height': 0.0,
            'max_height': 0.0,
            'avg_height': 0.0,
            'ground_contact_ratio': 0.0,
            'total_reward': 0.0,
            'avg_reward_per_step': 0.0,
            'max_reward': 0.0,
            'min_reward': 0.0,
            'episode_length': 0
        }
    
    def format_metrics(self, metrics: Dict[str, Any]) -> str:
        """
        Format metrics into a human-readable string for LLM feedback.
        
        Args:
            metrics: Dictionary of calculated metrics
        
        Returns:
            Formatted string with metrics
        """
        import config
        if hasattr(config, 'PURE_METRICS_ONLY') and config.PURE_METRICS_ONLY:
            return self.format_metrics_pure(metrics)
        
        output = "\n" + "="*70 + "\n"
        output += "OBJECTIVE PERFORMANCE METRICS\n"
        output += "="*70 + "\n\n"
        
        # Environment-specific sections
        if self.env_type == 'box2d' and 'LunarLander' in self.env_name:
            output += self._format_lunarlander_metrics(metrics)
        elif self.env_type == 'mujoco_locomotion':
            output += self._format_locomotion_metrics(metrics)
        elif self.env_type == 'mujoco_manipulation':
            output += self._format_manipulation_metrics(metrics)
        else:
            output += self._format_generic_metrics(metrics)
        
        output += "="*70 + "\n"
        return output
    
    def _format_lunarlander_metrics(self, metrics: Dict[str, Any]) -> str:
        """Format LunarLander-specific metrics."""
        output = ""
        
        # Landing metrics
        output += "LANDING:\n"
        output += f"  - Final position: ({metrics.get('final_x', 0):.3f}, {metrics.get('final_y', 0):.3f})\n"
        output += f"  - Landing accuracy: {metrics.get('landing_accuracy', 0):.1%}\n"
        output += f"  - Landing speed: {metrics.get('landing_speed', 0):.2f} m/s\n"
        output += f"  - Both legs contact: {metrics.get('leg_contact_ratio', 0):.1%} of episode\n\n"
        
        # Velocity metrics
        output += "VELOCITY:\n"
        output += f"  - Final velocity: ({metrics.get('final_vx', 0):.2f}, {metrics.get('final_vy', 0):.2f}) m/s\n"
        output += f"  - Average velocity: {metrics.get('avg_velocity', 0):.2f} m/s\n"
        output += f"  - Max velocity: {metrics.get('max_velocity', 0):.2f} m/s\n\n"
        
        # Angle/Stability metrics
        output += "STABILITY:\n"
        output += f"  - Final angle: {metrics.get('final_angle', 0):.3f} rad\n"
        output += f"  - Average angle: {metrics.get('avg_angle', 0):.3f} rad\n"
        output += f"  - Angle stability: {metrics.get('angle_stability', 0):.1%}\n"
        output += f"  - Descent smoothness: {metrics.get('descent_smoothness', 0):.1%}\n\n"
        
        # Height metrics
        output += "HEIGHT:\n"
        output += f"  - Average height: {metrics.get('avg_height', 0):.3f} m\n"
        output += f"  - Min/Max height: {metrics.get('min_height', 0):.3f} / {metrics.get('max_height', 0):.3f} m\n\n"
        
        # Reward
        output += "REWARD:\n"
        output += f"  - Total reward: {metrics.get('total_reward', 0):.2f}\n"
        output += f"  - Average per step: {metrics.get('avg_reward_per_step', 0):.3f}\n\n"
        
        output += f"EPISODE LENGTH: {metrics.get('episode_length', 0)} steps\n\n"
        
        return output
    
    def _format_locomotion_metrics(self, metrics: Dict[str, Any]) -> str:
        """Format locomotion environment metrics (HalfCheetah, Walker2d, etc.)."""
        output = ""
        
        # Movement metrics
        output += "MOVEMENT:\n"
        output += f"  - Forward displacement: {metrics.get('forward_displacement', 0):.2f} meters\n"
        output += f"  - Average velocity: {metrics.get('avg_velocity', 0):.2f} m/s\n"
        output += f"  - Max velocity: {metrics.get('max_velocity', 0):.2f} m/s\n"
        output += f"  - Min velocity: {metrics.get('min_velocity', 0):.2f} m/s\n\n"
        
        # Joint activity
        if metrics.get('joint_activity'):
            output += "JOINT ACTIVITY (std deviation):\n"
            for joint_name, activity in sorted(metrics['joint_activity'].items()):
                output += f"  - {joint_name:20s}: {activity:.3f}\n"
            output += "\n"
        
        # Coordination metrics
        output += "COORDINATION:\n"
        output += f"  - Symmetry score: {metrics.get('symmetry_score', 0):.3f}/1.0\n"
        output += f"  - Fall count: {metrics.get('fall_count', 0)}\n"
        output += f"  - Ground contact: {metrics.get('ground_contact_ratio', 0):.1%}\n\n"
        
        # Height metrics
        output += "HEIGHT:\n"
        output += f"  - Average height: {metrics.get('avg_height', 0):.3f} m\n"
        output += f"  - Minimum height: {metrics.get('min_height', 0):.3f} m\n\n"
        
        # Reward info
        output += "REWARD:\n"
        output += f"  - Total reward: {metrics.get('total_reward', 0):.2f}\n"
        output += f"  - Average per step: {metrics.get('avg_reward_per_step', 0):.3f}\n\n"
        
        output += f"EPISODE LENGTH: {metrics.get('episode_length', 0)} steps\n\n"
        
        return output
    
    def _format_manipulation_metrics(self, metrics: Dict[str, Any]) -> str:
        """Format manipulation environment metrics (Reacher, Pusher)."""
        output = ""
        
        # Target metrics (if available)
        if 'final_distance_to_target' in metrics:
            output += "TARGET REACHING:\n"
            output += f"  - Final distance to target: {metrics['final_distance_to_target']:.4f}\n"
            output += f"  - Minimum distance achieved: {metrics.get('min_distance_to_target', 0):.4f}\n"
            output += f"  - Average distance: {metrics.get('avg_distance_to_target', 0):.4f}\n\n"
        
        # Joint activity
        if metrics.get('joint_activity'):
            output += "JOINT ACTIVITY (std deviation):\n"
            for joint_name, activity in sorted(metrics['joint_activity'].items()):
                output += f"  - {joint_name:20s}: {activity:.3f}\n"
            output += "\n"
        
        # Coordination
        output += "COORDINATION:\n"
        output += f"  - Symmetry score: {metrics.get('symmetry_score', 0):.3f}/1.0\n\n"
        
        # Reward info
        output += "REWARD:\n"
        output += f"  - Total reward: {metrics.get('total_reward', 0):.2f}\n"
        output += f"  - Average per step: {metrics.get('avg_reward_per_step', 0):.3f}\n\n"
        
        output += f"EPISODE LENGTH: {metrics.get('episode_length', 0)} steps\n\n"
        
        return output
    
    def _format_generic_metrics(self, metrics: Dict[str, Any]) -> str:
        """Format generic metrics for unknown environments."""
        output = ""
        
        output += "REWARD:\n"
        output += f"  - Total reward: {metrics.get('total_reward', 0):.2f}\n"
        output += f"  - Average per step: {metrics.get('avg_reward_per_step', 0):.3f}\n"
        output += f"  - Max reward: {metrics.get('max_reward', 0):.3f}\n"
        output += f"  - Min reward: {metrics.get('min_reward', 0):.3f}\n\n"
        
        output += f"EPISODE LENGTH: {metrics.get('episode_length', 0)} steps\n\n"
        
        return output
    
    def format_metrics_pure(self, metrics: Dict[str, Any]) -> str:
        """Format metrics with PURE NUMBERS ONLY - no interpretative comments.
        
        BUG 2 FIX: Now filters metrics based on environment type to show only relevant ones.
        This prevents locomotion metrics (avg_height, fall_count, forward_displacement)
        from appearing for manipulation environments like Reacher-v5.
        """
        output = "\n" + "="*70 + "\n"
        output += "OBJECTIVE PERFORMANCE METRICS\n"
        output += "="*70 + "\n\n"
        
        # Define relevant metrics for each environment type
        locomotion_metrics = {
            'forward_displacement', 'avg_velocity', 'max_velocity', 'min_velocity',
            'avg_height', 'max_height', 'min_height', 'fall_count', 'ground_contact_ratio',
            'episode_length', 'total_reward', 'avg_reward_per_step', 'max_reward', 'min_reward',
            'symmetry_score', 'joint_activity'
        }
        
        manipulation_metrics = {
            'avg_distance_to_target', 'min_distance_to_target', 'final_distance_to_target',
            'episode_length', 'total_reward', 'avg_reward_per_step', 'max_reward', 'min_reward',
            'joint_activity', 'symmetry_score'
        }
        
        box2d_metrics = {
            'final_x', 'final_y', 'landing_accuracy', 'final_vx', 'final_vy',
            'avg_velocity', 'max_velocity', 'landing_speed', 'final_angle', 'avg_angle',
            'max_angle', 'angle_stability', 'avg_angular_velocity', 'both_legs_contact_frames',
            'leg_contact_ratio', 'avg_height', 'min_height', 'max_height', 'forward_displacement',
            'descent_smoothness', 'episode_length', 'total_reward', 'avg_reward_per_step',
            'max_reward', 'min_reward'
        }
        
        # Select relevant metrics based on env_type
        if self.env_type == 'mujoco_locomotion':
            relevant_metrics = locomotion_metrics
        elif self.env_type == 'mujoco_manipulation':
            relevant_metrics = manipulation_metrics
        elif self.env_type == 'box2d':
            relevant_metrics = box2d_metrics
        else:
            # Generic: show all metrics
            relevant_metrics = None
        
        # Format metrics (filtered or all)
        for key, value in sorted(metrics.items()):
            # Skip if not relevant for this env_type (unless generic)
            if relevant_metrics is not None and key not in relevant_metrics:
                continue
                
            if key == 'joint_activity' and isinstance(value, dict):
                if value:
                    output += "JOINT ACTIVITY:\n"
                    for joint_name, activity in sorted(value.items()):
                        output += f"  - {joint_name}: {activity:.4f}\n"
            elif isinstance(value, (int, float)):
                output += f"  - {key}: {value:.4f}\n"
            elif isinstance(value, bool):
                output += f"  - {key}: {value}\n"
        
        output += "="*70 + "\n"
        return output
