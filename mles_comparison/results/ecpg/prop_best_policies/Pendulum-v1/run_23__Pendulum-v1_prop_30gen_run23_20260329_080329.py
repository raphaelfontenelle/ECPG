import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.torque_limit = 2.0
        self.state_machine = 'swingup'
        self.swingup_threshold = 0.2
        self.upright_threshold = 0.02
        self.swingup_counter = 0
        self.upright_counter = 0
        self.target_theta = 0.0
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.integral_theta = 0.0
        self.prev_error = 0.0
        self.adaptive_kp = 20.0
        self.adaptive_kd = 3.0
        self.adaptive_ki = 0.03
        self.learning_rate = 0.003
        self.predictive_model = np.zeros(3)
        self.model_weights = np.array([1.0, 1.0, 1.0])
        self.model_bias = 0.0
        self.swingup_start = 0
        self.max_swingup_time = 60
        self.swingup_torque = 0.0
        self.last_action = 0.0
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        theta = np.arctan2(sin_theta, cos_theta)
        
        # State machine logic
        if self.state_machine == 'swingup':
            # Swing up phase - use energy-based control with better momentum transfer
            if abs(theta) < self.swingup_threshold:
                self.swingup_counter += 1
            else:
                self.swingup_counter = 0
                
            if self.swingup_counter > 30:
                self.state_machine = 'upright'
                self.swingup_counter = 0
                
            # Improved energy-based torque calculation
            energy = 0.5 * theta_dot * theta_dot - np.cos(theta)
            
            # Apply torque to build momentum when rod is near bottom
            if abs(theta) > 0.7 and abs(theta_dot) < 0.6:
                # Apply maximum torque to push upward when near bottom
                action = self.torque_limit if theta < 0 else -self.torque_limit
            elif energy < 0:
                # When energy is negative, apply torque to gain energy
                action = self.torque_limit if theta_dot > 0 else -self.torque_limit
            else:
                # When energy is positive, apply torque to swing upward
                action = self.torque_limit if theta < 0 else -self.torque_limit
                
            # Add phase-based control
            if abs(theta) > 0.85:
                # Apply extra torque when near bottom to overcome inertia
                action *= 1.4
                
        elif self.state_machine == 'upright':
            # Upright control with adaptive PID
            error = self.target_theta - theta
            self.integral_theta += error
            
            # Adaptive gains based on error magnitude
            if abs(error) > 1.2:
                self.adaptive_kp = 25.0
                self.adaptive_kd = 4.0
            elif abs(error) > 0.6:
                self.adaptive_kp = 20.0
                self.adaptive_kd = 3.0
            else:
                self.adaptive_kp = 16.0
                self.adaptive_kd = 2.2
                
            # PID with integral action
            action = self.adaptive_kp * error + self.adaptive_kd * theta_dot + self.adaptive_ki * self.integral_theta
            
            # Predictive component
            predicted_theta = np.dot(self.model_weights, [cos_theta, sin_theta, theta_dot]) + self.model_bias
            prediction_error = predicted_theta - theta
            action += 0.25 * prediction_error
            
            # Model update
            self.model_weights += self.learning_rate * prediction_error * np.array([cos_theta, sin_theta, theta_dot])
            self.model_bias += self.learning_rate * prediction_error
            
        # Clip to valid range
        action = np.clip(action, -self.torque_limit, self.torque_limit)
        
        # Additional damping near upright position
        if abs(theta) < 0.08 and abs(theta_dot) < 0.4:
            action *= 0.85
            
        # Ensure we don't get stuck in oscillation by adding small corrective torque
        if abs(theta) > 0.9 and abs(theta_dot) < 0.15:
            action += 0.15 * np.sign(theta_dot) if theta_dot != 0 else 0.15 * np.sign(theta)
            
        return np.full(self.action_dims, action)