import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp = 35.0
        self.kd = 10.0
        self.ki = 0.2
        self.integral_theta = 0.0
        self.prev_theta_error = 0.0
        self.prev_action = 0.0
        self.prev_theta = 0.0
        self.integral_theta_dot = 0.0
        self.prev_theta_dot = 0.0
        self.torque_bias = 0.0
        
    def __call__(self, state):
        # Extract state components
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        # Calculate theta from cos and sin
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Desired state: upright position (theta = 0) with zero velocity
        target_theta = 0.0
        target_theta_dot = 0.0
        
        # Calculate errors
        theta_error = target_theta - theta
        theta_dot_error = target_theta_dot - theta_dot
        
        # Integral term for theta error
        self.integral_theta += theta_error * 0.01  # dt = 0.01
        
        # Anti-windup: limit integral term
        self.integral_theta = np.clip(self.integral_theta, -8.0, 8.0)
        
        # PD control with integral action
        action = self.kp * theta_error + self.kd * theta_dot_error + self.ki * self.integral_theta
        
        # Apply torque scaling based on angle and velocity
        angle_from_vertical = np.abs(theta)
        
        # Apply stronger torque when pendulum is near horizontal to initiate swing
        if angle_from_vertical > np.pi / 2 - 0.1:  # Near horizontal
            action *= 2.0
        elif angle_from_vertical > np.pi / 4:  # Near vertical
            action *= 1.5
        else:  # Near upright
            action *= 1.0
            
        # Add bias to help with stabilization
        if np.abs(theta) < 0.05 and np.abs(theta_dot) < 0.05:
            action += np.sign(theta) * 0.10
            
        # Add oscillation for balance
        if np.abs(theta) < 0.1:
            oscillation = 0.02 * np.sin(5 * theta_dot)
            action += oscillation
            
        # Apply damping based on angular velocity
        if np.abs(theta_dot) < 0.1:
            action *= 0.8
            
        # Ensure consistent direction towards upright
        if theta > 0 and theta_dot > 0:
            action = np.abs(action) * 0.8
        elif theta < 0 and theta_dot < 0:
            action = -np.abs(action) * 0.8
            
        # Add corrective torque for stability
        if np.abs(theta) > 0.1:
            # Apply corrective torque to keep pendulum from falling
            corrective_torque = -0.5 * np.sign(theta) * np.abs(theta)
            action += corrective_torque
            
        # Apply swing-up torque when pendulum is near horizontal
        if angle_from_vertical > np.pi / 2 - 0.2:  # Near horizontal
            # Apply torque in direction that increases angular momentum
            swing_torque = 1.8 * np.sign(theta_dot) * np.abs(theta_dot) * np.cos(theta)
            action += swing_torque
            
        # Limit action to valid range
        action = np.clip(action, -2.0, 2.0)
        
        # Return as array with correct dimensions
        return np.array([action])