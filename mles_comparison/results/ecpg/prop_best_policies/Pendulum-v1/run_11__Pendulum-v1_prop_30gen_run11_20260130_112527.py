import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.state_machine = 'swingup'
        self.swingup_counter = 0
        self.upright_counter = 0
        self.target_theta = 0.0
        self.target_theta_dot = 0.0
        self.kp = 20.0
        self.kd = 5.0
        self.ki = 0.002
        self.integral_error = 0.0
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.prev_action = 0.0
        self.adaptive_gain = 1.0
        self.trajectory_memory = []
        self.memory_size = 10
        self.stability_counter = 0
        self.max_torque = 2.0
        self.min_torque = -2.0
        self.swingup_threshold = 0.3
        self.upright_threshold = 0.01
        self.trajectory_threshold = 0.07
        self.predictive_model = {'theta': 0.0, 'theta_dot': 0.0}
        self.model_update_counter = 0
        self.model_update_freq = 3
        self.omega = 0.0
        self.phase = 0.0
        self.oscillation_counter = 0
        self.oscillation_threshold = 5
        self.torque_history = []
        self.history_length = 12
        self.swingup_target = 0.0
        self.energy_threshold = 0.8
        self.swingup_phase = 0
        self.torque_integral = 0.0
        self.torque_derivative = 0.0
        self.prev_torque = 0.0
        self.stable_count = 0
        self.swingup_start = 0
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Predictive trajectory model
        if self.model_update_counter % self.model_update_freq == 0:
            self.predictive_model['theta'] = theta
            self.predictive_model['theta_dot'] = theta_dot
        self.model_update_counter += 1
        
        # State machine logic with adaptive thresholds
        if self.state_machine == 'swingup':
            if abs(theta) < np.pi - self.swingup_threshold:
                self.swingup_counter += 1
                if self.swingup_counter > 25:
                    self.state_machine = 'upright'
                    self.swingup_counter = 0
            else:
                self.swingup_counter = 0
        elif self.state_machine == 'upright':
            if abs(theta) > self.upright_threshold:
                self.upright_counter = 0
                self.state_machine = 'swingup'
            else:
                self.upright_counter += 1
                if self.upright_counter > 30:
                    self.state_machine = 'stable'
                    self.upright_counter = 0
        
        # Adaptive control parameters based on state
        self.adaptive_gain = 1.0 + 0.3 * np.tanh(abs(theta) - np.pi/3)
        
        # Oscillation detection and correction
        if len(self.torque_history) >= self.history_length:
            recent_torques = self.torque_history[-self.history_length:]
            torque_std = np.std(recent_torques)
            if torque_std > 0.7 and self.oscillation_counter < self.oscillation_threshold:
                self.oscillation_counter += 1
                self.kp *= 0.8
                self.kd *= 0.8
            elif self.oscillation_counter > 0:
                self.oscillation_counter = 0
                self.kp *= 1.2
                self.kd *= 1.2
        
        # Control logic
        if self.state_machine == 'swingup':
            # Energy-based swingup control with better initialization
            energy = 0.5 * theta_dot**2 - np.cos(theta)
            torque_direction = 1.0 if theta < 0 else -1.0
            torque_magnitude = 3.0 * (1.0 - abs(cos_theta)) + 1.0
            action = torque_direction * torque_magnitude
            
            # Add predictive component
            if abs(theta) < np.pi/2:
                action += 0.3 * (self.predictive_model['theta_dot'] - theta_dot)
                
            # Ensure action is strong enough to swing up
            if abs(theta) > np.pi/3:
                action *= 1.2
                
            # Add energy-based correction
            if energy < -0.1:
                action += 0.5 * (1.0 - abs(cos_theta))
                
        elif self.state_machine == 'upright':
            # PID with adaptive gains and integral term
            theta_error = self.target_theta - theta
            theta_dot_error = self.target_theta_dot - theta_dot
            
            self.integral_error += theta_error * 0.01
            self.integral_error = np.clip(self.integral_error, -1.5, 1.5)
            
            # Adaptive gains
            kp_adapted = self.kp * self.adaptive_gain
            kd_adapted = self.kd * self.adaptive_gain
            
            action = kp_adapted * theta_error + kd_adapted * theta_dot_error + self.ki * self.integral_error
            
            # Stability boost near upright
            if abs(theta) < 0.015:
                action *= 0.25
                
        else:  # stable
            # Robust control with predictive correction
            theta_error = self.target_theta - theta
            theta_dot_error = self.target_theta_dot - theta_dot
            
            # Add predictive feedforward
            theta_pred = self.predictive_model['theta'] + self.predictive_model['theta_dot'] * 0.15
            theta_error_pred = self.target_theta - theta_pred
            
            action = self.kp * theta_error + self.kd * theta_dot_error + self.ki * self.integral_error
            action += 0.3 * theta_error_pred
            
            # Add damping
            action -= 0.3 * theta_dot
            
        # Add hysteresis to prevent oscillation
        if abs(action - self.prev_action) < 0.015:
            action = self.prev_action
            
        # Clip action
        action = np.clip(action, self.min_torque, self.max_torque)
        
        # Update history
        self.prev_action = action
        self.torque_history.append(action)
        if len(self.torque_history) > self.history_length:
            self.torque_history.pop(0)
            
        return np.array([action])