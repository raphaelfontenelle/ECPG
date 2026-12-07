import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.target_theta = 0.0
        self.kp = 30.0
        self.kd = 5.0
        self.ki = 0.01
        self.integral_error = 0.0
        self.prev_error = 0.0
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.max_torque = 2.0
        self.swingup_threshold = 0.2
        self.balance_threshold = 0.02
        self.swingup_timer = 0
        self.balance_timer = 0
        self.swingup_phase = True
        self.balance_phase = False
        self.energy_threshold = 1.2
        self.damping_factor = 0.4
        self.adaptive_gain_factor = 0.03
        self.kp_swingup = 5.0
        self.kd_swingup = 1.5
        self.kp_balance = 30.0
        self.kd_balance = 5.0
        self.ki_balance = 0.01
        self.swingup_target = 0.0
        self.swingup_gain = 20.0
        self.balance_gain = 15.0
        self.max_velocity = 8.0
        self.min_energy = 0.5
        self.max_energy = 2.0
        self.swingup_energy = 0.0
        self.energy_accumulator = 0.0
        self.swingup_counter = 0
        self.control_mode = 'swingup'
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        # Calculate current theta
        theta = np.arctan2(sin_theta, cos_theta)
        
        # State machine logic
        if self.control_mode == 'swingup':
            # Calculate energy
            energy = 0.5 * theta_dot**2 - np.cos(theta)
            
            # Check if we've reached upright position
            if abs(theta) < self.balance_threshold and abs(theta_dot) < 0.15:
                self.control_mode = 'balance'
                self.integral_error = 0.0
                self.prev_error = 0.0
                self.prev_theta = theta
                self.prev_theta_dot = theta_dot
                self.swingup_counter = 0
                action = -self.kp_balance * theta - self.kd_balance * theta_dot
            else:
                # Swingup control with energy-based approach
                torque = 0.0
                
                # Apply torque to increase energy
                if energy < self.max_energy:
                    # Calculate torque based on angular velocity and position
                    torque_direction = np.sign(theta_dot) if abs(theta_dot) > 0.1 else np.sign(theta)
                    torque = self.swingup_gain * torque_direction * np.abs(theta_dot) + 0.9 * np.sign(theta) * np.abs(theta)
                    
                    # Add damping to prevent oscillation
                    torque -= self.damping_factor * theta_dot
                    
                    # Ensure we're applying torque in the right direction to swing up
                    if abs(theta) > 0.5:
                        torque += 0.9 * np.sign(theta) * (1 - abs(theta))
                    
                    # Add energy-based correction
                    if energy < self.min_energy:
                        torque += 2.0 * (self.min_energy - energy)
                        
                else:
                    # Maintain upright position with small corrections
                    torque = -self.kp_swingup * theta - self.kd_swingup * theta_dot
                    
                action = np.clip(torque, -self.max_torque, self.max_torque)
                
        else:  # Balance phase
            # PID control with integral action
            error = self.target_theta - theta
            self.integral_error += error * 0.01
            derivative_error = theta_dot - self.prev_theta_dot
            
            # Adaptive gains
            self.kp_balance += self.adaptive_gain_factor * abs(error)
            self.kd_balance += self.adaptive_gain_factor * abs(derivative_error)
            
            # Clamp gains
            self.kp_balance = np.clip(self.kp_balance, 10.0, 40.0)
            self.kd_balance = np.clip(self.kd_balance, 4.0, 20.0)
            
            # PID with integral
            action = self.kp_balance * error + self.kd_balance * derivative_error + self.ki_balance * self.integral_error
            
            # Anti-windup
            self.integral_error = np.clip(self.integral_error, -10.0, 10.0)
            
            # Ensure action stays within bounds
            action = np.clip(action, -self.max_torque, self.max_torque)
            
            # Switch back to swingup if pendulum falls too far
            if abs(theta) > 3.0:
                self.control_mode = 'swingup'
                self.integral_error = 0.0
                self.prev_error = 0.0
                self.prev_theta = 0.0
                self.prev_theta_dot = 0.0
                
        # Store previous values
        self.prev_theta = theta
        self.prev_theta_dot = theta_dot
        
        return np.array([action])