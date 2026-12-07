import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.max_torque = 2.0
        self.torque_history = []
        self.state_history = []
        self.mode = 'swingup'
        self.kp_swingup = 4.0
        self.kd_swingup = 1.2
        self.kp_balance = 35.0
        self.kd_balance = 7.0
        self.swingup_gain = 2.8
        self.balance_gain = 1.8
        self.damping_gain = 1.2
        self.stable_threshold = 0.015
        self.stable_window = 5
        self.stable_counter = 0
        self.stable = False
        self.initial_torque = 0.0
        self.initial_torque_duration = 0
        self.initial_torque_min = 1.3
        self.initial_torque_max = 1.7
        self.integral_error = 0.0
        self.prev_error = 0.0
        self.reset_counter = 0
        self.max_reset = 100
        self.target_theta = 0.0
        self.target_theta_dot = 0.0
        self.swingup_threshold = 0.5
        self.balance_threshold = 0.09
        self.max_angle = 3.14159
        self.stable_duration = 0
        self.stable_min_duration = 25
        self.integral_term = 0.0
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.integral_limit = 2.0
        self.energy_integral = 0.0
        self.last_theta = 0.0
        self.last_theta_dot = 0.0
        self.oscillation_counter = 0
        self.oscillation_threshold = 0.35
        self.swingup_start_time = 0
        self.swingup_duration = 0
        self.energy_threshold = 0.1
        self.adaptive_gain = 1.0
        self.torque_saturate = 0.0
        self.torque_saturate_duration = 0
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        # Calculate theta from sin and cos
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Store history
        self.state_history.append([theta, theta_dot])
        if len(self.state_history) > 100:
            self.state_history.pop(0)
            
        # Apply initial torque if needed
        if self.initial_torque_duration > 0:
            torque = self.initial_torque
            self.initial_torque_duration -= 1
        else:
            # Calculate control components
            if abs(theta) > self.swingup_threshold:
                # Swingup phase
                torque = self._swingup_control(theta, theta_dot)
            else:
                # Balance phase
                torque = self._balance_control(theta, theta_dot)
            
            # Clip torque
            torque = np.clip(torque, -self.max_torque, self.max_torque)
        
        # Store torque
        self.torque_history.append(torque)
        if len(self.torque_history) > 50:
            self.torque_history.pop(0)
            
        self.reset_counter += 1
        if self.reset_counter > self.max_reset:
            self.reset_counter = 0
            
        return np.array([torque])
        
    def _swingup_control(self, theta, theta_dot):
        # Energy-based swingup control with improved parameters
        energy = 0.5 * theta_dot**2 - np.cos(theta)
        energy = max(0, energy)
        
        # Control law with improved parameters
        torque = self.swingup_gain * np.sign(theta) * (1.0 - abs(theta)/self.max_angle) + self.kd_swingup * theta_dot
        torque += 0.30 * energy * np.sign(theta)
        
        # Prevent overshoot near vertical
        if abs(theta) < 0.12:
            torque *= 0.25
            
        # Add damping near vertical to prevent oscillation
        if abs(theta) < 0.18:
            torque -= self.damping_gain * theta_dot
            
        # Ensure minimum torque to initiate movement
        if abs(theta) > 0.38 and abs(torque) < 0.65:
            torque = np.sign(torque) * 0.65
            
        # Add energy-based torque to help swing up
        if abs(theta) < 0.80:
            torque += 0.45 * energy * np.sign(theta)
            
        # Add oscillation control to ensure proper swing dynamics
        if abs(theta) < self.oscillation_threshold:
            self.oscillation_counter += 1
            if self.oscillation_counter > 6:
                torque += 0.35 * np.sign(theta_dot) * (1.0 - abs(theta)/self.max_angle)
        else:
            self.oscillation_counter = 0
            
        # Improve torque during swingup
        if abs(theta) < 0.25 and abs(theta_dot) < 0.5:
            torque += 0.5 * np.sign(theta_dot) * (1.0 - abs(theta)/self.max_angle)
            
        # Adaptive gain based on energy
        if energy > self.energy_threshold:
            self.adaptive_gain = 1.0 + 0.2 * (energy / self.energy_threshold)
            torque *= self.adaptive_gain
            
        # Saturate torque to prevent overcontrol
        if abs(torque) > 1.5 and self.torque_saturate_duration == 0:
            self.torque_saturate = np.sign(torque) * 1.5
            self.torque_saturate_duration = 3
        elif self.torque_saturate_duration > 0:
            torque = self.torque_saturate
            self.torque_saturate_duration -= 1
            
        return torque
        
    def _balance_control(self, theta, theta_dot):
        # PID control for balance with adaptive gains
        error = -theta
        error_dot = -theta_dot
        
        # Update integral error
        self.integral_error += error * 0.02  # Assuming 50 Hz update rate
        self.integral_error = np.clip(self.integral_error, -self.integral_limit, self.integral_limit)
        
        # PID control with adaptive gains
        torque = self.kp_balance * error + self.kd_balance * error_dot + 0.12 * self.integral_error
        
        # Add damping when near vertical
        if abs(theta) < 0.04:
            torque -= 2.2 * theta_dot
            
        # Stabilization when close to upright
        if abs(theta) < self.stable_threshold:
            self.stable_counter += 1
            if self.stable_counter > self.stable_window:
                self.stable = True
        else:
            self.stable_counter = 0
            self.stable = False
            
        # Reduce gain when stable to prevent oscillations
        if self.stable:
            torque *= 0.18
            
        # Ensure minimum torque for correction
        if abs(torque) < 0.22 and abs(theta) > 0.018:
            torque = np.sign(torque) * 0.22
            
        # Maintain stabilization for minimum duration
        if self.stable:
            self.stable_duration += 1
            if self.stable_duration < self.stable_min_duration:
                torque *= 1.25
        else:
            self.stable_duration = 0
            
        # Add additional damping when close to vertical
        if abs(theta) < 0.03:
            torque -= 0.65 * theta_dot
            
        # Add oscillation control for better stability
        if abs(theta) < 0.055:
            torque += 0.12 * np.sin(theta_dot * 5)  # Small oscillation to stabilize
            
        # Improve control near vertical
        if abs(theta) < 0.02:
            torque *= 0.8
            
        return torque
        
    def reset(self):
        self.torque_history = []
        self.state_history = []
        self.mode = 'swingup'
        self.reset_counter = 0
        self.stable = False
        self.stable_counter = 0
        self.initial_torque = np.random.uniform(self.initial_torque_min, self.initial_torque_max)
        self.initial_torque_duration = 12
        self.integral_error = 0.0
        self.prev_error = 0.0
        self.target_theta = 0.0
        self.target_theta_dot = 0.0
        self.swingup_threshold = 0.5
        self.balance_threshold = 0.09
        self.max_angle = 3.14159
        self.stable_duration = 0
        self.stable_min_duration = 25
        self.integral_term = 0.0
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.integral_limit = 2.0
        self.energy_integral = 0.0
        self.last_theta = 0.0
        self.last_theta_dot = 0.0
        self.oscillation_counter = 0
        self.oscillation_threshold = 0.35
        self.swingup_start_time = 0
        self.swingup_duration = 0
        self.energy_threshold = 0.1
        self.adaptive_gain = 1.0
        self.torque_saturate = 0.0
        self.torque_saturate_duration = 0