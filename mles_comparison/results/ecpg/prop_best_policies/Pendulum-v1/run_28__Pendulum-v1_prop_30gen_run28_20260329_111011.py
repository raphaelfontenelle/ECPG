import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp = 35.0
        self.kd = 7.0
        self.swingup_threshold = 0.8
        self.swingup_gain = 12.0
        self.gravity = 9.81
        self.length = 1.0
        self.max_torque = 2.0
        self.swingup_target = 0.0
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.integration_term = 0.0
        self.prev_action = 0.0
        self.stable_counter = 0
        self.stable_threshold = 30
        self.stable_angle = 0.015
        self.stable_velocity = 0.015
        self.swingup_phase = True
        self.stabilization_start_angle = 0.75
        self.corrective_gain = 0.6
        self.damping_factor = 0.7
        self.oscillation_threshold = 0.12
        self.stabilization_gain = 1.3
        self.integral_windup = 1.2
        self.adaptive_kp = 35.0
        self.adaptive_kd = 7.0
        self.feedback_gain = 0.25
        self.smoothness_factor = 0.35
        self.swingup_counter = 0
        self.stable_window = 0
        self.stable_window_size = 12
        self.stable_angle_threshold = 0.025
        self.stable_velocity_threshold = 0.025
        self.damping_near_upright = 0.9
        self.corrective_threshold = 0.06
        self.corrective_strength = 0.35
        self.stabilization_window = 0
        self.stabilization_window_size = 18
        self.corrective_damping = 0.15
        self.early_stop_threshold = 0.05
        self.early_stop_counter = 0
        self.max_stable_time = 150
        self.integral_term = 0.0
        self.prev_error = 0.0
        self.integral_windup = 2.0
        self.damping_near_upright = 0.9
        self.corrective_gain = 0.95
        self.stable_window = 0
        self.stable_window_size = 14
        self.corrective_action = 0.0
        self.torque_history = []
        self.torque_window = 5
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Determine phase
        if abs(theta) < self.stabilization_start_angle:
            # Stabilization phase
            self.swingup_phase = False
            target_theta = 0.0
            target_theta_dot = 0.0
            
            theta_error = target_theta - theta
            theta_dot_error = target_theta_dot - theta_dot
            
            # Adaptive gains based on error
            self.adaptive_kp = 35.0 + 2.5 * np.tanh(abs(theta_error))
            self.adaptive_kd = 7.0 + 1.2 * np.tanh(abs(theta_dot_error))
            
            # Add integral term for better stabilization
            self.integration_term += theta_error * 0.02
            self.integration_term = np.clip(self.integration_term, -self.integral_windup, self.integral_windup)
            
            action = self.adaptive_kp * theta_error + self.adaptive_kd * theta_dot_error + 0.15 * self.integration_term
            
            # Add damping to reduce oscillations when near upright
            if abs(theta) < self.corrective_threshold:
                action *= self.damping_near_upright
                
            # Check if we are stabilizing
            if abs(theta) < self.stable_angle_threshold and abs(theta_dot) < self.stable_velocity_threshold:
                self.stable_window += 1
            else:
                self.stable_window = 0
                
        else:
            # Swingup phase with improved logic
            self.swingup_phase = True
            if abs(theta) > 1.35:
                # If pendulum is near horizontal, apply maximum torque in direction of motion
                action = np.sign(theta_dot) * self.swingup_gain * 0.65
            else:
                # Apply torque to swing up toward vertical
                if theta < 0:
                    action = self.swingup_gain * 0.75
                else:
                    action = -self.swingup_gain * 0.75
                    
            # Add damping to prevent excessive oscillation
            if abs(theta) > 0.95:
                action *= 0.3
                
        # Apply velocity-based damping
        if abs(theta_dot) > 5.5:
            action *= 0.15
            
        # Apply corrective torque when approaching upright position
        if abs(theta) < 0.12 and abs(theta_dot) > 0.25:
            # Add small corrective torque to dampen oscillations
            action += -self.corrective_gain * theta_dot * 0.45
            
        # Apply small corrective torque to maintain stability after swingup
        if self.stable_window > self.stable_window_size:
            # Add small correction to prevent drift
            action += np.random.normal(0, 0.005)
            
        # Smoothness improvement
        action = action * (1 - self.smoothness_factor) + self.prev_action * self.smoothness_factor
        
        # Clip action
        action = np.clip(action, -self.max_torque, self.max_torque)
        
        self.prev_action = action
        
        return np.array([action])