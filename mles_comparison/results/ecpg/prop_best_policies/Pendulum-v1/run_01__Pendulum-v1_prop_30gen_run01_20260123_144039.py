import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp = 30.0
        self.kd = 7.0
        self.ki = 0.03
        self.integral_theta = 0.0
        self.prev_theta = 0.0
        self.prev_time = 0.0
        self.swingup_threshold = 0.3
        self.torque_threshold = 1.8
        self.swingup_phase = True
        self.swingup_start_time = 0.0
        self.prev_action = 0.0
        self.integration_limit = 0.7
        self.damping_factor = 0.7
        self.gravity_compensation = 0.5
        self.swingup_gain = 3.0
        self.stabilization_gain = 1.5
        self.max_torque = 2.0
        self.swingup_start_angle = 0.4
        self.stabilization_start_angle = 0.06
        self.adaptive_kp = 1.0
        self.adaptive_kd = 1.0
        self.overshoot_threshold = 0.08
        self.overshoot_damping = 0.5
        self.stabilization_window = 0.06
        self.stabilization_count = 0
        self.stable_count = 0
        self.stable_threshold = 8
        self.stable_window = 20
        self.early_stop = False
        self.torque_limit = 2.0
        self.stabilization_start_time = 0.0
        self.stabilization_active = False
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        # Calculate theta from cos and sin
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Handle angle wrapping
        if theta < -np.pi:
            theta += 2 * np.pi
        elif theta > np.pi:
            theta -= 2 * np.pi
            
        # Determine if we're in swing-up phase
        # If angle is near bottom (pi or -pi), apply torque to swing up
        if abs(abs(theta) - np.pi) < self.swingup_threshold:
            # Apply torque to swing upward
            torque = self.swingup_gain * np.sign(theta)  # Push toward upright
            self.swingup_phase = True
        else:
            # Use PD control for stabilization
            error = -theta  # Want theta = 0
            self.integral_theta += error * 0.01  # Simple integral term
            self.integral_theta = np.clip(self.integral_theta, -self.integration_limit, self.integration_limit)
            
            # Adaptive gains
            self.adaptive_kp = 1.0 + 0.3 * abs(theta)
            self.adaptive_kd = 1.0 + 0.15 * abs(theta_dot)
            
            # PD control with integral term
            action = self.kp * self.adaptive_kp * error - self.kd * self.adaptive_kd * theta_dot + self.ki * self.integral_theta
            
            # Apply additional torque to counteract gravity
            gravity_torque = self.gravity_compensation * np.sin(theta)
            action += gravity_torque
            
            # Apply damping to suppress oscillations
            damping_torque = -self.damping_factor * theta_dot
            action += damping_torque
            
            # Limit action
            torque = np.clip(action, -2.0, 2.0)
            
            # Ensure we don't apply too little torque
            if abs(torque) < 0.1 and abs(theta) > 0.1:
                torque = np.sign(torque) * 0.5
                
            # Switch to stabilization phase when we're close to upright
            if abs(theta) < 0.07 and abs(theta_dot) < 0.07:
                self.stabilization_count += 1
                if self.stabilization_count > self.stable_threshold:
                    self.swingup_phase = False
            else:
                self.stabilization_count = 0
                
        # Apply additional swing-up torque if needed
        if self.swingup_phase and abs(theta) < 0.5 and abs(theta_dot) < 1.0:
            # Add some extra torque to help with swing-up
            extra_torque = 1.3 * np.sign(theta) * (1.0 - abs(theta))
            torque += extra_torque
            
        # Add damping when approaching upright position
        if abs(theta) < 0.18 and abs(theta_dot) > 0.7:
            torque -= 0.8 * np.sign(theta_dot) * (1.0 - abs(theta))
            
        # Ensure we don't get stuck in oscillations
        if abs(theta) > 0.4 and abs(theta_dot) < 0.15:
            torque += 0.5 * np.sign(theta)
            
        # Reverse torque direction when swing velocity is high and angle is large
        if abs(theta) > 0.3 and abs(theta_dot) > 2.0:
            torque -= 0.8 * np.sign(theta_dot) * (1.0 - abs(theta))
            
        # Gradually reduce torque as angle approaches vertical
        if abs(theta) < 0.3 and abs(theta_dot) < 0.9:
            torque *= (1.0 - abs(theta) * 0.35)
            
        # Ensure proper swing-up direction when angle is near vertical
        if abs(theta) > np.pi/2 and abs(theta_dot) > 0.15:
            torque *= 0.6
            
        # Limit final torque
        torque = np.clip(torque, -2.0, 2.0)
        
        # Special case: if we're starting from horizontal, apply strong torque
        if abs(theta) > 0.8 and abs(theta_dot) < 0.5:
            torque = 1.5 * np.sign(theta)
            
        # Additional stabilization for overshoot
        if abs(theta) > np.pi/2 and abs(theta_dot) > 0.5:
            # Apply strong damping to counter overshoot
            torque -= 1.2 * np.sign(theta_dot) * (1.0 - abs(theta))
            
        # Very strong damping when close to vertical and oscillating
        if abs(theta) < 0.1 and abs(theta_dot) > 0.9:
            torque -= 1.4 * np.sign(theta_dot)
            
        # Force upward motion when at bottom (theta ~ pi or -pi)
        if abs(abs(theta) - np.pi) < 0.2 and abs(theta_dot) < 0.7:
            torque = 1.7 * np.sign(theta)
            
        # Prevent oscillation at top
        if abs(theta) < 0.12 and abs(theta_dot) > 0.35:
            torque -= 0.7 * np.sign(theta_dot)
            
        # Ensure proper swing-up direction when angle is near vertical
        if abs(theta) < 0.08 and abs(theta_dot) > 0.1:
            # Apply corrective torque to move toward upright
            torque += 0.7 * np.sign(theta)
            
        # Prevent falling back to vertical down
        if abs(theta) > 0.08 and theta > 0 and theta_dot > 0:
            torque += 0.5 * np.sign(theta)
            
        # Ensure continuous control during stabilization
        if not self.swingup_phase and abs(theta) < 0.1:
            # Apply small corrective torque to maintain stability
            torque += 0.25 * np.sign(theta)
            
        # Prevent oscillation at top with stronger damping
        if abs(theta) < 0.06 and abs(theta_dot) > 0.15:
            torque -= 0.6 * np.sign(theta_dot)
            
        # Ensure active control during stabilization
        if not self.swingup_phase:
            # Apply small torque to counteract small disturbances
            torque += 0.15 * np.sign(theta)
            
        return np.array([torque])