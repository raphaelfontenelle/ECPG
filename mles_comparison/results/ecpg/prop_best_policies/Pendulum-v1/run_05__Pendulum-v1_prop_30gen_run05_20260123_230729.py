import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.state_machine = 0
        self.transition_counter = 0
        self.transition_threshold = 25
        self.trajectory_memory = []
        self.memory_size = 15
        self.adaptive_kp = 22.0
        self.adaptive_kd = 6.0
        self.swingup_threshold = 0.8
        self.upright_threshold = 0.001
        self.max_torque = 2.0
        self.min_torque = -2.0
        self.swingup_phase = 0
        self.swingup_counter = 0
        self.reset_counter = 0
        self.reset_threshold = 35
        self.swingup_target = 0.0
        self.integral_error = 0.0
        self.prev_error = 0.0
        self.stable_counter = 0
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.swingup_start_theta = 0.0
        self.swingup_start_theta_dot = 0.0
        self.prev_action = 0.0
        self.action_history = []
        self.action_memory_size = 8
        self.swingup_start_time = 0
        self.stabilization_start_time = 0
        self.prev_cos_theta = 1.0
        self.prev_sin_theta = 0.0
        self.omega = 0.0
        self.theta_integral = 0.0
        self.theta_dot_integral = 0.0
        self.swingup_start_time = 0
        self.stabilization_start_time = 0
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        theta = np.arctan2(sin_theta, cos_theta)
        
        # State machine with adaptive control
        if self.state_machine == 0:  # Swingup phase
            action = self._swingup_control(theta, theta_dot)
            if cos_theta > self.swingup_threshold:
                self.state_machine = 1
                self.transition_counter = 0
                self.stabilization_start_time = 0
        elif self.state_machine == 1:  # Stabilization phase
            action = self._stabilization_control(theta, theta_dot)
            self.transition_counter += 1
            self.stabilization_start_time += 1
            if self.transition_counter > self.transition_threshold and abs(theta) < self.upright_threshold and abs(theta_dot) < 0.002:
                self.state_machine = 2
                self.transition_counter = 0
        else:  # Fine-tuning phase
            action = self._fine_tune_control(theta, theta_dot)
            
        # Adaptive parameter adjustment based on performance
        self._update_adaptive_parameters(theta, theta_dot)
        
        # Add predictive element using trajectory memory
        if len(self.trajectory_memory) >= self.memory_size:
            action += self._predictive_component()
            
        # Clip action
        action = np.clip(action, self.min_torque, self.max_torque)
        
        # Reset if pendulum falls too far
        if self.reset_counter > self.reset_threshold and abs(theta) > 1.7:
            self.state_machine = 0
            self.transition_counter = 0
            self.reset_counter = 0
            action = 0.0
        else:
            self.reset_counter += 1
            
        # Store current state
        self.trajectory_memory.append((theta, theta_dot))
        if len(self.trajectory_memory) > self.memory_size:
            self.trajectory_memory.pop(0)
            
        # Store action for predictive component
        self.action_history.append(action)
        if len(self.action_history) > self.action_memory_size:
            self.action_history.pop(0)
            
        return np.array([action])
    
    def _swingup_control(self, theta, theta_dot):
        # Energy-based swingup with better timing and direction
        if abs(theta) < 0.03:  # Near upright, start applying torque to stabilize
            return 0.0
            
        # Apply torque to swing up based on angle and velocity
        torque = 0.0
        
        # If pendulum is below horizontal, apply torque to swing it up
        if theta < 0:  # Below horizontal
            # Apply positive torque to swing up
            torque = self.max_torque * 0.85
        else:  # Above horizontal
            # Apply negative torque to swing up
            torque = -self.max_torque * 0.85
            
        # Adjust based on angular velocity
        if (theta < 0 and theta_dot > 0) or (theta > 0 and theta_dot < 0):
            # Swinging toward upright, apply more torque
            torque *= 1.1
        elif (theta < 0 and theta_dot < 0) or (theta > 0 and theta_dot > 0):
            # Swinging away from upright, reduce torque
            torque *= 0.25
            
        # Add damping to prevent overshoot
        if abs(theta) > 0.65:
            torque *= 0.45
            
        # Ensure we're swinging toward the upright position
        if theta < -0.1 and theta_dot < 0:
            torque = -self.max_torque * 0.75
        elif theta > 0.1 and theta_dot > 0:
            torque = self.max_torque * 0.75
            
        # Add damping based on angular velocity
        if abs(theta_dot) > 0.45:
            torque -= 0.12 * np.sign(theta_dot)
            
        # Ensure we're swinging toward the upright position
        if abs(theta) < 0.07 and abs(theta_dot) < 0.025:
            torque = 0.0
            
        return torque
            
    def _stabilization_control(self, theta, theta_dot):
        # PID with adaptive gains
        error = 0.0 - theta
        self.integral_error += error * 0.01
        derivative = (error - self.prev_error) / 0.01
        self.prev_error = error
        
        # Apply PID control
        action = self.adaptive_kp * error + 0.01 * self.integral_error - self.adaptive_kd * theta_dot
        
        # Limit torque during stabilization
        action = np.clip(action, -1.5, 1.5)
        
        # Add damping based on angular velocity
        if abs(theta_dot) > 0.45:
            action -= 0.25 * np.sign(theta_dot)
            
        # Add damping based on error magnitude
        if abs(error) < 0.015:
            action -= 0.06 * np.sign(theta_dot)
            
        # Add corrective torque to maintain upright position
        if abs(theta) < 0.015 and abs(theta_dot) < 0.015:
            action = 0.0
            
        return action
        
    def _fine_tune_control(self, theta, theta_dot):
        # Proportional control with integral action and modified gains
        if len(self.trajectory_memory) > 0:
            avg_theta = np.mean([t[0] for t in self.trajectory_memory])
            error = 0.0 - theta
            integral = np.sum([t[0] for t in self.trajectory_memory]) * 0.0006
            action = self.adaptive_kp * error + 0.0006 * integral - self.adaptive_kd * theta_dot
        else:
            action = self.adaptive_kp * (-theta) - self.adaptive_kd * theta_dot
            
        # Additional damping for fine tuning
        action *= 0.75
            
        # Add velocity-based damping
        if abs(theta_dot) > 0.25:
            action -= 0.12 * np.sign(theta_dot)
            
        # Add error-based damping
        if abs(theta) < 0.005:
            action *= 0.6
            
        # Add small corrective torque to maintain position
        if abs(theta) < 0.0005:
            action = 0.0
            
        return action
        
    def _predictive_component(self):
        # Simple linear prediction with modified coefficients
        if len(self.trajectory_memory) < 3:
            return 0.0
        theta_history = [t[0] for t in self.trajectory_memory]
        theta_dot_history = [t[1] for t in self.trajectory_memory]
        
        # Predict next theta using last two points
        if len(theta_history) >= 2:
            predicted_theta = 2 * theta_history[-1] - theta_history[-2]
            predicted_theta_dot = 2 * theta_dot_history[-1] - theta_dot_history[-2]
            
            # Apply correction with modified weights
            correction = 0.1 * (0.0 - predicted_theta) - 0.012 * predicted_theta_dot
            return correction
        return 0.0
        
    def _update_adaptive_parameters(self, theta, theta_dot):
        # Adaptive gains based on error magnitude with modified thresholds
        error_magnitude = abs(theta)
        if error_magnitude > 1.2:
            self.adaptive_kp = 26.0
            self.adaptive_kd = 6.0
        elif error_magnitude > 0.6:
            self.adaptive_kp = 23.0
            self.adaptive_kd = 5.5
        else:
            self.adaptive_kp = 22.0
            self.adaptive_kd = 6.0
            
        # Add additional damping when near upright
        if error_magnitude < 0.01:
            self.adaptive_kd = 7.0
            self.adaptive_kp = 30.0
            
        # Adjust for oscillation damping
        if len(self.action_history) >= 2:
            recent_actions = self.action_history[-2:]
            if abs(recent_actions[0] - recent_actions[1]) > 0.35:
                self.adaptive_kd += 0.35
                self.adaptive_kp += 0.35
                
        # Limit max gains
        self.adaptive_kp = min(self.adaptive_kp, 34.0)
        self.adaptive_kd = min(self.adaptive_kd, 7.5)