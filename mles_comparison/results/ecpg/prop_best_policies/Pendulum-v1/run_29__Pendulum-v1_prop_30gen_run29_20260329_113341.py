import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.max_torque = 2.0
        self.theta_target = 0.0
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.integral_theta = 0.0
        self.kp = 30.0
        self.kd = 5.0
        self.ki = 0.1
        self.swingup_threshold = 0.7
        self.swingup_gain = 20.0
        self.stable_zone = 0.01
        self.velocity_threshold = 0.05
        self.damping_gain = 0.5
        self.feedback_gain = 0.3
        self.integral_limit = 10.0
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Normalize angle to [-pi, pi]
        while theta > np.pi:
            theta -= 2 * np.pi
        while theta < -np.pi:
            theta += 2 * np.pi
            
        # Determine control mode based on angle and velocity
        if abs(theta) > self.swingup_threshold:
            # Swing-up mode: apply torque to bring pendulum up
            kp = self.kp
            kd = self.kd
            target_theta = 0.0  # Upright position
        elif abs(theta) < self.stable_zone and abs(theta_dot) < self.velocity_threshold:
            # Stabilization mode: maintain upright position
            kp = self.kp
            kd = self.kd
            target_theta = 0.0
        else:
            # Downward swing mode: counteract gravity
            kp = self.kp
            kd = self.kd
            target_theta = 0.0
            
        error = target_theta - theta
        action = kp * error - kd * theta_dot
        
        # Apply torque limits
        action = np.clip(action, -self.max_torque, self.max_torque)
        
        # Add swing-up feedforward term
        if abs(theta) > self.swingup_threshold:
            # Apply additional torque to help swing up
            feedforward = self.swingup_gain * np.sign(theta_dot) * np.abs(theta_dot) ** 0.5
            action += feedforward
            action = np.clip(action, -self.max_torque, self.max_torque)
            
        # Add corrective term when near upright position
        if abs(theta) < self.stable_zone and abs(theta_dot) < self.velocity_threshold:
            # Add small correction to stabilize at upright
            correction = -0.3 * theta_dot
            action += correction
            action = np.clip(action, -self.max_torque, self.max_torque)
            
        # Add damping term to reduce oscillations
        if abs(theta) > np.pi/4 and abs(theta_dot) > 0.1:
            damping = -0.2 * theta_dot
            action += damping
            action = np.clip(action, -self.max_torque, self.max_torque)
            
        # Add integral control for accumulated error
        self.integral_theta += error * 0.01  # Assuming 100 steps per second
        self.integral_theta = np.clip(self.integral_theta, -self.integral_limit, self.integral_limit)
        integral_term = self.ki * self.integral_theta
        action += integral_term
        action = np.clip(action, -self.max_torque, self.max_torque)
        
        # Add feedback control based on position
        if abs(theta) < np.pi/2:
            feedback = self.feedback_gain * np.sin(theta) * np.abs(theta_dot)
            action += feedback
            action = np.clip(action, -self.max_torque, self.max_torque)
            
        return np.array([action])