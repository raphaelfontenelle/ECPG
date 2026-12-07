import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.max_torque = 2.0
        self.kp = 15.0
        self.kd = 3.0
        self.ki = 0.2
        self.integral_error = 0.0
        self.prev_error = 0.0
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.swingup_threshold = 0.12
        self.stabilize_threshold = 0.015
        self.energy_threshold = 0.7
        self.swingup_timer = 0
        self.stabilize_timer = 0
        self.state = 'swingup'
        self.target_theta = 0.0
        self.target_theta_dot = 0.0
        self.prev_cos_theta = 1.0
        self.prev_sin_theta = 0.0
        self.damping_factor = 0.25
        self.swingup_gain = 3.0
        self.stabilize_gain = 1.2
        self.energy_integral = 0.0
        self.prev_energy = 0.0
        self.adaptive_kp = 15.0
        self.adaptive_kd = 3.0
        self.learning_rate = 0.001
        self.oscillation_amplitude = 0.0
        self.oscillation_frequency = 0.0
        self.stable_count = 0
        self.prev_theta_dot_sign = 0
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        theta = np.arctan2(sin_theta, cos_theta)
        
        if self.state == 'swingup':
            torque = self.swingup_control(theta, theta_dot, cos_theta, sin_theta)
            if abs(theta) < self.swingup_threshold and abs(theta_dot) < self.stabilize_threshold:
                self.state = 'stabilize'
                self.stabilize_timer = 0
                self.stable_count = 0
        elif self.state == 'stabilize':
            torque = self.stabilization_control(theta, theta_dot)
            self.stabilize_timer += 1
            # Reset if not stable for too long
            if self.stabilize_timer > 120:
                self.state = 'swingup'
                self.swingup_timer = 0
                self.stable_count = 0
        else:
            torque = 0.0
            
        torque = np.clip(torque, -self.max_torque, self.max_torque)
        
        self.prev_theta = theta
        self.prev_theta_dot = theta_dot
        self.prev_cos_theta = cos_theta
        self.prev_sin_theta = sin_theta
        
        return np.full(self.action_dims, torque)
    
    def swingup_control(self, theta, theta_dot, cos_theta, sin_theta):
        energy = 0.5 * theta_dot**2 - cos_theta
        if energy < self.energy_threshold:
            if abs(theta) < 0.3:  # Near upright
                torque = -self.kp * theta - self.kd * theta_dot
            else:
                # Apply torque to increase energy
                if theta_dot > 0:
                    torque = self.swingup_gain * (1.0 - cos_theta) * np.abs(theta_dot) + 1.5
                else:
                    torque = -self.swingup_gain * (1.0 + cos_theta) * np.abs(theta_dot) - 1.5
        else:
            torque = -self.kp * theta - self.kd * theta_dot
            
        # Add corrective torque when swinging left to prevent overshooting
        if theta < -0.3 and theta_dot < 0:
            torque += 0.7 * (1.0 - cos_theta)
            
        # Add energy-based feedback
        if energy > self.energy_threshold:
            self.energy_integral += (energy - self.energy_threshold) * 0.025
            self.energy_integral = np.clip(self.energy_integral, -1.5, 1.5)
            torque += self.energy_integral
            
        # Add oscillatory component for smoother motion
        if abs(theta) > 0.2:
            oscillation = 0.5 * np.sin(3 * theta) * np.abs(theta_dot)
            torque += oscillation
            
        # Ensure torque is applied in the right direction to swing up
        if abs(theta) < 0.25 and abs(theta_dot) < 0.3:
            torque += np.sign(theta_dot) * 1.5
            
        # Add damping to prevent continuous rotation
        if abs(theta) > 0.9 and abs(theta_dot) > 0.5:
            torque *= 0.3
            
        return torque
    
    def stabilization_control(self, theta, theta_dot):
        error = self.target_theta - theta
        self.integral_error += error * 0.025
        self.integral_error = np.clip(self.integral_error, -2.0, 2.0)
        
        derivative = theta_dot - self.prev_theta_dot
        action = self.kp * error + self.kd * derivative + self.ki * self.integral_error
        
        # Add damping to prevent oscillations
        damping = -self.damping_factor * theta_dot
        action += damping
        
        # Ensure we don't apply excessive torque when near upright
        if abs(theta) < 0.03:
            action *= 0.12
            self.stable_count += 1
            if self.stable_count > 10:
                self.state = 'swingup'
                self.stable_count = 0
        else:
            self.stable_count = 0
            
        # Add velocity-based damping
        if abs(theta_dot) > 1.5:
            action -= 0.35 * (abs(theta_dot) - 1.5)
            
        # Add small periodic perturbation to maintain stability
        perturbation = 0.05 * np.sin(4 * theta_dot)
        action += perturbation
        
        # Reduce torque when approaching upright to avoid overshoot
        if abs(theta) < 0.1 and abs(theta_dot) < 0.5:
            action *= 0.5
            
        # Apply corrective torque only when moving away from upright
        theta_dot_sign = np.sign(theta_dot)
        if self.prev_theta_dot_sign != 0 and theta_dot_sign != self.prev_theta_dot_sign:
            action *= 0.2
            
        self.prev_theta_dot_sign = theta_dot_sign
        
        return action