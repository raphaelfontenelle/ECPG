import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp = 35.0
        self.kd = 8.0
        self.integral_theta = 0.0
        self.prev_theta = 0.0
        self.prev_time = 0.0
        self.torque_scale = 1.0
        self.swingup_phase = True
        self.swingup_threshold = 0.2
        self.stable_threshold = 0.015
        self.target_theta = 0.0
        self.max_torque = 2.0
        self.min_torque = -2.0
        self.prev_action = 0.0
        self.swingup_counter = 0
        self.stable_counter = 0
        
    def __call__(self, state):
        # Extract state components
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        # Calculate theta from cos and sin
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Determine if we're in swing-up phase or stabilization phase
        if abs(theta) < self.stable_threshold:
            self.swingup_phase = False
            self.stable_counter += 1
        elif abs(theta) > np.pi/2:
            self.swingup_phase = True
            self.stable_counter = 0
        elif self.stable_counter > 5:
            self.swingup_phase = False
            
        # Desired theta is 0 (upright position)
        error = self.target_theta - theta
        
        # Integral term for theta
        self.integral_theta += error * 0.02  # Assuming 50 Hz control
        
        # Anti-windup
        self.integral_theta = np.clip(self.integral_theta, -10.0, 10.0)
        
        # PD control with integral term
        action = self.kp * error + self.kd * theta_dot + 0.1 * self.integral_theta
        
        # Clip to valid range
        action = np.clip(action, self.min_torque, self.max_torque)
        
        # Swing-up strategy: apply torque when pendulum is near horizontal
        if self.swingup_phase and abs(theta) < np.pi/4 and abs(theta_dot) < 1.0:
            # Apply torque in direction of motion to build momentum
            if theta_dot > 0:
                action += 2.0
            else:
                action -= 2.0
                
        # Additional damping when near upright
        if abs(theta) < self.swingup_threshold:  # Near upright
            action *= 0.4
            
        # Reverse torque when angle exceeds 90 degrees
        if abs(theta) > np.pi/2:
            action = -np.sign(action) * min(abs(action), 1.8)
            
        # Scale torque based on angular deviation
        torque_scale = min(1.0, abs(theta) / (np.pi/3))
        action *= torque_scale
        
        # Add corrective force to stabilize at top
        if abs(theta) < 0.15:
            action -= 0.25 * theta_dot
            
        # Reduce torque near vertical to prevent overshoot
        if abs(theta) < 0.03:
            action *= 0.4
            
        # Ensure we're not applying too much torque when near vertical
        if abs(theta) < 0.08 and abs(theta_dot) < 0.3:
            action *= 0.6
            
        # Adjust torque based on how far from vertical we are
        if abs(theta) > np.pi/3:
            # Apply more aggressive control when far from vertical
            action *= 1.3
        elif abs(theta) > np.pi/6:
            # Moderate control
            action *= 1.1
            
        # Velocity-based damping
        if abs(theta_dot) > 5.0:
            action *= 0.6
            
        # Prevent excessive torque near vertical
        if abs(theta) < 0.05:
            action *= 0.3
            
        # Improve stabilization near vertical
        if abs(theta) < 0.02:
            action *= 0.2
            
        # Apply corrective torque to stabilize at top
        if abs(theta) < 0.05 and abs(theta_dot) < 0.5:
            action = -0.2 * theta_dot
            
        # Reduce oscillations by damping at bottom
        if abs(theta) < 0.1 and abs(theta_dot) > 2.0:
            action *= 0.6
            
        # Prevent excessive oscillations
        if abs(theta) > np.pi/2 - 0.1 and abs(theta_dot) > 3.0:
            action *= 0.8
            
        # Ensure torque is not too small for swingup
        if self.swingup_phase and abs(action) < 0.3:
            action = np.sign(action) * 0.3
            
        # Prevent oscillations during swingup
        if self.swingup_phase and abs(theta) < np.pi/6 and abs(theta_dot) > 1.0:
            action *= 0.65
            
        # Stabilize when near vertical
        if abs(theta) < 0.05 and abs(theta_dot) < 0.2:
            action = -0.1 * theta_dot
            
        # Final torque clamping
        action = np.clip(action, self.min_torque, self.max_torque)
        
        return np.array([action])