import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.t = 0
        self.target_theta = 0.0
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.integral_error = 0.0
        self.integral_theta_dot = 0.0
        self.torque_limit = 2.0
        self.kp = 35.0
        self.kd = 8.0
        self.ki = 0.35
        self.max_torque = 2.0
        self.min_torque = -2.0
        self.phase = 'swingup'
        self.swingup_counter = 0
        self.stable_counter = 0
        self.energy_threshold = 0.95
        self.stable_threshold = 0.02
        self.stable_velocity_threshold = 0.05
        self.reset_counter = 0
        self.max_reset = 5
        self.energy_buffer = []
        self.energy_window = 10
        self.prev_energy = 0.0
        self.stabilize_threshold = 10
        self.stable_window = 5
        self.stable_count = 0
        self.noise_level = 0.012
        self.last_action = 0.0
        self.prev_torque = 0.0
        self.torque_integral = 0.0
        self.torque_derivative = 0.0
        self.swingup_kp = 30.0
        self.swingup_kd = 7.5
        self.stable_kp = 42.0
        self.stable_kd = 10.0
        self.stable_ki = 0.25
        self.stable_integral = 0.0
        self.stable_integral_limit = 1.6
        self.stable_error_history = []
        self.stable_error_window = 8
        self.stable_mode = False
        self.swingup_kp2 = 18.0
        self.swingup_kd2 = 5.5
        self.max_energy = 0.0
        self.energy_reset = 0
        self.stable_target = 0.0
        self.stable_tolerance = 0.03
        self.stable_velocity_tolerance = 0.08
        self.swingup_threshold = 0.12
        self.swingup_velocity_threshold = 0.42
        self.swingup_integral = 0.0
        self.swingup_integral_limit = 1.2
        self.prev_action = 0.0
        self.action_history = []
        self.action_window = 5
        self.damping_factor = 0.06

    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Phase detection and switching
        if self.phase == 'swingup':
            self.swingup_counter += 1
            energy = 0.5 * theta_dot**2 - np.cos(theta)
            self.energy_buffer.append(energy)
            if len(self.energy_buffer) > self.energy_window:
                self.energy_buffer.pop(0)
            
            if energy > self.energy_threshold or self.swingup_counter > 130:
                self.phase = 'stabilize'
                self.swingup_counter = 0
                self.stable_counter = 0
                self.integral_error = 0.0
                self.integral_theta_dot = 0.0
                self.torque_integral = 0.0
                self.prev_torque = 0.0
                self.stable_integral = 0.0
                self.stable_error_history = []
        elif self.phase == 'stabilize':
            if abs(theta) > 0.4:
                self.reset_counter += 1
                if self.reset_counter > self.max_reset:
                    self.phase = 'swingup'
                    self.reset_counter = 0
                    self.swingup_counter = 0
                    self.stable_counter = 0
                    self.integral_error = 0.0
                    self.integral_theta_dot = 0.0
                    self.torque_integral = 0.0
                    self.prev_torque = 0.0
                    self.stable_integral = 0.0
                    self.stable_error_history = []
            else:
                self.reset_counter = 0
        
        # Control logic
        if self.phase == 'swingup':
            # Energy-based swingup with improved strategy
            energy = 0.5 * theta_dot**2 - np.cos(theta)
            action = 0.0
            
            # Apply torque to move toward upright
            if theta < 0:
                action = self.swingup_kp * (0.0 - theta) - self.swingup_kd * theta_dot
            else:
                action = -self.swingup_kp * theta - self.swingup_kd * theta_dot
                
            # Add energy boosting
            if energy < 0.6:
                action *= (1.0 + 0.6 * (0.6 - energy))
                
            # Ensure torque is applied correctly
            if abs(theta) > 0.1:
                if (theta > 0 and theta_dot > 0) or (theta < 0 and theta_dot < 0):
                    action = -action
                    
            # Add corrective torque when pendulum is near vertical
            if abs(theta) > 1.25:
                action += 0.35 * np.sign(theta) * abs(theta) ** 1.25
                
            # Prevent excessive oscillation
            if abs(theta_dot) > 2.5:
                action *= 0.5
                
            # Stabilize at vertical position
            if abs(theta) < 0.08 and abs(theta_dot) < 0.4:
                self.phase = 'stabilize'
                self.stable_counter = 0
                self.integral_error = 0.0
                self.torque_integral = 0.0
                self.stable_integral = 0.0
                self.stable_error_history = []
                
        elif self.phase == 'stabilize':
            # PID control with adaptive gains
            error = self.target_theta - theta
            error_dot = 0.0 - theta_dot
            
            # PID action with integral component
            self.stable_integral += error * 0.035
            
            # Clamp integral term to prevent windup
            self.stable_integral = np.clip(self.stable_integral, -self.stable_integral_limit, self.stable_integral_limit)
            
            # Add error history for damping
            self.stable_error_history.append(error)
            if len(self.stable_error_history) > self.stable_error_window:
                self.stable_error_history.pop(0)
            
            # PID action
            action = (self.stable_kp * error + 
                     self.stable_kd * error_dot + 
                     self.stable_ki * self.stable_integral)
            
            # Add damping when velocity is high
            if abs(theta_dot) > 2.2:
                action *= (1.0 - 0.4 * min(1.0, abs(theta_dot) / 8.0))
                
            # Torque limiting
            torque_limit = self.torque_limit * (1.0 - 0.35 * abs(theta_dot) / 8.0)
            action = np.clip(action, -torque_limit, torque_limit)
            
            # Prevent oscillations
            if abs(error) < 0.02 and abs(error_dot) < 0.065:
                self.stable_counter += 1
                if self.stable_counter > 5:
                    action *= 0.91
            else:
                self.stable_counter = 0
                
            # Add damping term to reduce oscillation
            if len(self.action_history) > 0:
                action -= self.damping_factor * (action - self.prev_action)
                
        # Add noise to exploration
        action += np.random.normal(0, self.noise_level)
        
        # Limit action
        action = np.clip(action, self.min_torque, self.max_torque)
        
        # Store previous values
        self.prev_theta = theta
        self.prev_theta_dot = theta_dot
        self.last_action = action
        self.prev_action = action
        self.action_history.append(action)
        if len(self.action_history) > self.action_window:
            self.action_history.pop(0)
        
        return np.array([action])