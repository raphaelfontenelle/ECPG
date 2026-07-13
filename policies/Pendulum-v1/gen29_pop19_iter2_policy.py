import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp = 25.0
        self.kd = 8.0
        self.ki = 0.05
        self.integral_error = 0.0
        self.prev_theta = 0.0
        self.prev_action = 0.0
        self.swingup_threshold = 0.25
        self.max_torque = 2.0
        self.prev_theta_dot = 0.0
        self.prev_cos_theta = 1.0
        self.prev_sin_theta = 0.0
        self.torque_limit = 2.0
        self.integral_limit = 40.0
        self.damping_threshold = 0.015
        self.stabilization_threshold = 0.003
        self.overshoot_threshold = 0.12
        self.oscillation_threshold = 0.7
        self.stable_count = 0
        self.stable_threshold = 25
        self.swingup_phase = True
        self.stabilization_started = False
        self.last_theta = 0.0
        self.swingup_counter = 0
        self.max_swingup_steps = 45
        self.swingup_torque = 2.3
        self.stabilization_torque = 0.5
        self.max_angle = 0.0
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Desired theta is 0 (upright position)
        error = 0.0 - theta
        
        # Add integral term for steady-state error reduction
        self.integral_error += error * 0.01
        self.integral_error = np.clip(self.integral_error, -self.integral_limit, self.integral_limit)
        
        # PD control with integral term
        action = self.kp * error + self.ki * self.integral_error - self.kd * theta_dot
        
        # Clip to valid range
        action = np.clip(action, -self.torque_limit, self.torque_limit)
        
        # Special handling for swingup phase
        if abs(theta) > self.swingup_threshold:
            self.swingup_phase = True
            # Apply extra torque to initiate swingup
            if theta_dot > 0:
                # Rod is swinging downward, apply torque to swing up
                action += 2.0
            else:
                # Rod is swinging upward, apply torque to swing up
                action -= 2.0
                
            # Increase swingup torque if needed
            if abs(theta) < 0.45 and abs(theta_dot) < 0.45:
                action += 1.0
                
            self.swingup_counter += 1
            if self.swingup_counter > self.max_swingup_steps:
                self.swingup_phase = False
                self.swingup_counter = 0
                
        else:
            self.swingup_phase = False
            # Stabilization phase
            if abs(theta) < 0.09 and abs(theta_dot) < 0.09:
                # Apply small corrective torque to maintain upright position
                action += -0.4 * theta_dot
                
            # Apply damping to prevent oscillation
            if abs(theta) < 0.18 and abs(theta_dot) > 0.9:
                action *= 0.32
                
            # Enhanced damping based on angular velocity and direction
            if abs(theta_dot) > 1.8 and abs(theta) < 0.27:
                # Apply damping when oscillating fast
                action *= 0.32
                
            # Prevent oscillation by reducing torque when approaching upright
            if abs(theta) < 0.09 and abs(theta_dot) > 0.45:
                action *= 0.28
                
            # Early damping to prevent large oscillations
            if abs(theta) > 0.27 and abs(theta_dot) > 0.9:
                action *= 0.48
                
            # Ensure torque is applied in correct direction for swingup
            if abs(theta) > 0.45 and abs(theta_dot) < 0.18:
                # Apply extra torque to continue swingup
                if theta_dot < 0:
                    action += 0.9
                else:
                    action -= 0.9
                    
            # Add damping when approaching upright to prevent oscillations
            if abs(theta) < self.damping_threshold and abs(theta_dot) > 0.09:
                action *= 0.13
                
            # Reduce torque near upright to prevent overshooting
            if abs(theta) < 0.09:
                action *= 0.35
                
            # Stabilization logic
            if abs(theta) < 0.04 and abs(theta_dot) < 0.04:
                self.stable_count += 1
            else:
                self.stable_count = 0
                
            if self.stable_count > self.stable_threshold:
                # Apply very small corrective torque to maintain stability
                action += -0.08 * theta_dot
                
        # Apply proportional control based on angle
        if abs(theta) > 0.45:
            # Larger torque for larger angles
            action += 1.5 * np.sign(theta)
            
        # Prevent extreme torque application
        action = np.clip(action, -self.torque_limit, self.torque_limit)
        
        # Special case: if the pendulum is hanging vertically, apply torque to swing it up
        if abs(theta) > 0.93 and abs(theta_dot) < 0.13:
            # Apply strong torque to swing up
            if theta > 0:
                action = 2.0
            else:
                action = -2.0
                
        return np.full(self.action_dims, action)