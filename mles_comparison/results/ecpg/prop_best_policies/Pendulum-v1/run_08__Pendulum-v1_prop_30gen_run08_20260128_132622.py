import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.t = 0
        self.theta_history = []
        self.theta_dot_history = []
        self.torque_history = []
        self.max_history = 50
        self.kp = 12.0
        self.kd = 1.5
        self.ki = 0.002
        self.integral_error = 0.0
        self.prev_error = 0.0
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.reset_counter = 0
        self.reset_threshold = 200
        self.reward_history = []
        self.reward_window = 20
        self.learning_phase = True
        self.learning_window = 500
        self.max_torque = 2.0
        self.min_torque = -2.0
        self.stability_counter = 0
        self.stable_threshold = 0.01
        self.omega_target = 0.0
        self.phase_target = 0.0
        self.omega = 0.0
        self.phase = 0.0
        self.target_omega = 0.0
        self.target_phase = 0.0
        self.learning_rate = 0.015
        self.adaptive_gain = 1.0
        self.trajectory = []
        self.trajectory_length = 100
        self.control_mode = 'pid'
        self.predictive_model = {'a': 0.0, 'b': 0.0, 'c': 0.0}
        self.stabilize_phase = False
        self.stabilize_counter = 0
        self.stabilize_threshold = 15
        self.swingup_threshold = np.pi / 4
        self.stable_threshold = 0.01
        self.omega_stable = 0.01
        self.max_torque_stable = 1.9
        self.min_torque_stable = -1.9
        self.omega_target_stable = 0.0
        self.phase_target_stable = 0.0
        self.swingup_phase = True
        self.swingup_counter = 0
        self.max_omega = 8.0
        self.min_omega = -8.0
        self.swingup_threshold = np.pi / 3
        self.stabilize_counter = 0
        self.stabilize_threshold = 12
        self.omega_stable = 0.03
        self.omega_target_stable = 0.0
        self.phase_target_stable = 0.0
        self.omega_target = 0.0
        self.phase_target = 0.0
        self.target_theta = 0.0
        self.target_theta_dot = 0.0
        self.swingup_start = False
        self.stable_start = False
        self.swingup_time = 0
        self.stable_time = 0
        self.torque_limit = 2.0
        self.max_torque = 2.0
        self.min_torque = -2.0
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Early swing-up control
        if abs(theta) > np.pi / 2:
            action = 1.8 * np.sign(theta_dot) if theta_dot != 0 else 0.7
        else:
            # PID control with improved swing-up
            error = -theta
            self.integral_error += error * 0.02
            self.integral_error = np.clip(self.integral_error, -10.0, 10.0)
            
            if self.prev_theta != 0.0:
                theta_dot_filtered = (theta - self.prev_theta) / 0.02
                theta_dot_filtered = np.clip(theta_dot_filtered, -15.0, 15.0)
            else:
                theta_dot_filtered = theta_dot
                
            action = self.kp * error + self.ki * self.integral_error - self.kd * theta_dot_filtered
            
            # Swing-up assistance with better angle detection
            if abs(theta) > self.swingup_threshold:
                # Apply torque to move towards upright position
                torque_direction = np.sign(theta_dot) if abs(theta_dot) > 0.1 else np.sign(theta)
                if torque_direction == 0:
                    torque_direction = 1 if theta < 0 else -1
                action += 1.6 * torque_direction
            else:
                # Stabilization near upright
                if abs(theta) < self.stable_threshold:
                    self.stabilize_phase = True
                    self.stabilize_counter += 1
                    if self.stabilize_counter > self.stabilize_threshold:
                        action -= 0.25 * theta_dot
                else:
                    self.stabilize_phase = False
                    self.stabilize_counter = 0
                    
        # Continuous stabilization
        if abs(theta) < 0.1:  # Near upright position
            action -= 0.4 * theta_dot  # Add PD control for stabilization
            action -= 0.08 * theta      # Add proportional term for stabilization
        else:
            # Use swing-up torque for initial motion
            if abs(theta) > 0.5:
                torque_direction = np.sign(theta_dot) if abs(theta_dot) > 0.1 else np.sign(theta)
                if torque_direction == 0:
                    torque_direction = 1 if theta < 0 else -1
                action += 0.9 * torque_direction
        
        # Adaptive torque limits
        torque_limit = self.max_torque * (1.0 - 0.2 * abs(theta_dot) / 8.0)
        action = np.clip(action, -torque_limit, torque_limit)
        
        # Ensure action is within bounds
        action = np.clip(action, -2.0, 2.0)
        
        # Store history
        self.theta_history.append(theta)
        self.theta_dot_history.append(theta_dot)
        self.torque_history.append(action)
        
        if len(self.theta_history) > self.max_history:
            self.theta_history.pop(0)
            self.theta_dot_history.pop(0)
            self.torque_history.pop(0)
            
        # Update previous values
        self.prev_theta = theta
        self.prev_theta_dot = theta_dot
        
        # Update time
        self.t += 1
        
        return np.array([action])