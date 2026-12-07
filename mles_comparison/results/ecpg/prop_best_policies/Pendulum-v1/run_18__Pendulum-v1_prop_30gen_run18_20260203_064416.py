import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp = 25.0
        self.kd = 6.0
        self.ki = 0.003
        self.integral_theta = 0.0
        self.prev_theta = 0.0
        self.prev_time = 0.0
        self.swingup_threshold = 0.75
        self.stabilize_threshold = 0.003
        self.swingup_gain = 45.0
        self.stabilize_gain = 35.0
        self.max_torque = 2.0
        self.min_torque = -2.0
        self.prev_action = 0.0
        self.swingup_phase = True
        self.prev_cos_theta = 0.0
        self.prev_sin_theta = 0.0
        self.torque_integral = 0.0
        self.torque_derivative = 0.0
        self.prev_torque = 0.0
        self.stable_count = 0
        self.theta_history = []
        self.theta_dot_history = []
        self.torque_history = []
        self.prev_theta_dot = 0.0
        self.stabilization_start = False
        self.stable_window = 0
        self.stable_threshold = 0.003
        self.overshoot_count = 0
        self.overshoot_threshold = 0.015
        self.swingup_counter = 0
        self.stable_counter = 0
        self.prev_error = 0.0
        self.prev_theta_dot = 0.0
        self.integral_term = 0.0
        self.prev_theta_error = 0.0
        self.adaptive_kp = self.kp
        self.adaptive_kd = self.kd
        self.torque_limit = 2.0
        self.damping_factor = 0.45
        self.stabilization_start = False
        self.stable_window = 0
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.integral_term = 0.0
        self.prev_error = 0.0
        self.stable_counter = 0
        self.stable_window = 0
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.integral_term = 0.0
        self.prev_error = 0.0
        self.stabilized = False
        self.stable_start = 0
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Determine if we're in swingup or stabilization phase
        if cos_theta < self.swingup_threshold:
            # Swingup phase: use energy-based control
            if abs(theta) > np.pi/2:  # When pendulum is near bottom
                action = self.swingup_gain * np.sign(theta_dot)
            else:
                action = self.swingup_gain * np.sin(theta)
                
            # Add damping to prevent oscillation
            action -= self.damping_factor * theta_dot
            
            # Ensure action stays within bounds
            action = np.clip(action, self.min_torque, self.max_torque)
            
            # Add feedforward term for better swingup
            action += 0.35 * np.sign(theta) * np.abs(theta_dot) ** 0.5
            
            # Add momentum control
            if abs(theta_dot) > 0.5 and abs(theta) < 0.5:
                action += 0.35 * np.sign(theta_dot)
                
        else:
            # Stabilization phase: precise control
            desired_theta = 0.0
            error = desired_theta - theta
            
            # Use PID control with adaptive gains
            self.adaptive_kp = self.kp * (1.0 + 0.25 * abs(theta))
            self.adaptive_kd = self.kd * (1.0 + 0.15 * abs(theta_dot))
            action = self.adaptive_kp * error - self.adaptive_kd * theta_dot
            
            # Add integral term for stabilization
            self.integral_term += error * 0.01
            self.integral_term = np.clip(self.integral_term, -2.0, 2.0)
            action += self.ki * self.integral_term
            
            # Add small corrective torque to dampen oscillations
            if abs(error) < self.stabilize_threshold:
                action -= 0.35 * theta_dot
                
            # Ensure action stays within bounds
            action = np.clip(action, self.min_torque, self.max_torque)
            
            # Add feedforward term for better stabilization
            action += 0.12 * np.sign(theta) * np.abs(theta_dot) ** 0.5
            
            # Add damping based on velocity
            if abs(theta_dot) > 1.0:
                action -= 0.35 * np.sign(theta_dot)
                
            # Check for stabilization
            if abs(theta) < self.stable_threshold and abs(theta_dot) < self.stable_threshold:
                self.stable_window += 1
            else:
                self.stable_window = 0
                
            # If stable for 20 consecutive steps, reduce gains to prevent overshoot
            if self.stable_window > 20:
                action *= 0.88
                
            # Apply small oscillation damping to prevent overcontrol
            if self.stable_window > 10:
                action *= 0.94
                
            # Add small corrective torque based on error derivative
            error_derivative = error - self.prev_error
            action += 0.06 * error_derivative
            
            self.prev_error = error
            
            # Ensure continuous control after stabilization
            if self.stable_window > 5:
                self.stabilized = True
                
            if self.stabilized:
                # Add small corrective torque to maintain position
                action += 0.05 * np.sin(theta) * np.abs(theta_dot) ** 0.5
                
        return np.full(self.action_dims, action)