import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp = 25.0
        self.kd = 7.0
        self.ki = 0.012
        self.integral_theta = 0.0
        self.prev_theta = 0.0
        self.torque_limit = 2.0
        self.stabilization_threshold = 0.0025
        self.velocity_threshold = 0.01
        self.swingup_phase = True
        self.stabilization_start = False
        self.last_time = 0
        
    def __call__(self, state):
        # Extract state components
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        # Calculate theta from cos and sin
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Desired theta is 0 (upright position)
        error = 0.0 - theta
        
        # Add integral term for better steady-state performance
        self.integral_theta += error * 0.01
        integral_term = self.ki * self.integral_theta
        
        # PD control with integral
        action = self.kp * error - self.kd * theta_dot + integral_term
        
        # Add anti-windup
        self.integral_theta = np.clip(self.integral_theta, -8.0, 8.0)
        
        # Apply additional damping when approaching upright position
        if abs(theta) < 0.1 and abs(theta_dot) < 0.15:
            action *= 0.7
            
        # Apply torque direction based on angle and velocity
        if abs(theta) > np.pi / 2:
            # When pendulum is below horizontal, apply torque to swing it up
            if theta_dot > 0:
                action = max(action, 0.0)
            else:
                action = min(action, 0.0)
                
        # Add small corrective torque to stabilize at upright position
        if abs(theta) < 0.002:
            action *= 0.001
            
        # Increase torque during swing-up phase
        if abs(theta) > np.pi / 3:
            action *= 1.25
            
        # Boost torque when approaching horizontal to build momentum
        if abs(theta) > np.pi / 3 and abs(theta) < np.pi / 2:
            action *= 1.03
            
        # Apply saturation limit to prevent large torque spikes
        action = np.clip(action, -self.torque_limit, self.torque_limit)
        
        # Add corrective damping to prevent oscillation
        if abs(theta) > np.pi / 4 and abs(theta_dot) > 0.2:
            action *= 0.5
            
        # Reduce torque when approaching vertical to prevent overshoot
        if abs(theta) < 0.08 and abs(theta_dot) > 0.1:
            action *= 0.1
            
        # Special handling for stabilization phase
        if abs(theta) < self.stabilization_threshold and abs(theta_dot) < self.velocity_threshold:
            # Stabilize with minimal control
            action = 0.0
            
        # More aggressive control when near upright
        if abs(theta) < 0.003 and abs(theta_dot) < 0.006:
            action *= 0.001
            
        # Prevent oscillation by applying counter-torque when overshooting
        if abs(theta) > 0.02 and abs(theta_dot) > 0.04:
            if (theta > 0 and theta_dot > 0) or (theta < 0 and theta_dot < 0):
                action *= 0.2
                
        # Ensure torque is applied appropriately during swing-up
        if abs(theta) > np.pi / 4 and abs(theta_dot) < 0.3:
            action *= 1.01
            
        # Detect downward motion and apply corrective torque
        if abs(theta) > np.pi / 4 and theta_dot > 0.06:
            # If moving downward and angle is large, apply corrective torque
            action += 0.15
            
        # Final saturation
        action = np.clip(action, -self.torque_limit, self.torque_limit)
        
        # Return as array with correct dimensions
        return np.array([action])