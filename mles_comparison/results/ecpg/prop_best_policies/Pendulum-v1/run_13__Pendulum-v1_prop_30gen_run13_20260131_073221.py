import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp = 120.0
        self.kd = 35.0
        self.ki = 0.8
        self.integral_theta = 0.0
        self.prev_theta = 0.0
        self.prev_time = 0.0
        self.damping_threshold = 3.0
        self.max_torque = 2.0
        self.theta_threshold = np.pi / 5
        self.theta_dot_threshold = 2.5
        self.torque_deadzone = 0.06
        self.integral_limit = 3.0
        self.swingup_gain = 1.8
        self.balance_gain = 0.6
        self.stabilization_threshold = 0.05
        self.stabilization_velocity_threshold = 0.1
        self.swingup_threshold = np.pi / 3
        self.swingup_gain_high = 2.5
        self.swingup_gain_low = 0.3
        self.gravity_compensation = 1.0
        self.swingup_phase = True
        self.stabilization_phase = False
        self.stable_count = 0
        self.prev_theta_dot = 0.0
        self.prev_action = 0.0
        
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
            
        # Desired theta is 0 (upright position)
        error = 0.0 - theta
        
        # Add integral term for steady-state error
        self.integral_theta += error * 0.02  # Assuming 50 Hz update rate
        self.integral_theta = np.clip(self.integral_theta, -self.integral_limit, self.integral_limit)
        
        # PD control with integral
        action = self.kp * error - self.kd * theta_dot + self.ki * self.integral_theta
        
        # Apply swing-up gain based on angle
        if abs(theta) > self.swingup_threshold:
            # Use higher gain when far from upright to overcome gravity
            action *= self.swingup_gain_high
        else:
            # Use lower gain when near upright to prevent overshoot
            action *= self.swingup_gain_low
            
        # Add gravity compensation
        gravity_torque = -self.gravity_compensation * np.sin(theta)
        action += gravity_torque
        
        # Apply damping when velocity is high
        if abs(theta_dot) > self.damping_threshold:
            action *= 0.3
            
        # Invert torque when passing vertical to prevent overshoot
        if abs(theta) > self.theta_threshold and np.sign(theta_dot) == np.sign(theta):
            action = -action
            
        # Add deadzone to avoid small oscillations
        if abs(action) < self.torque_deadzone:
            action = 0.0
            
        # Apply additional damping near upright position
        if abs(theta) < self.stabilization_threshold and abs(theta_dot) < self.stabilization_velocity_threshold:
            action *= self.balance_gain
            
        # Detect stabilization
        if abs(theta) < self.stabilization_threshold and abs(theta_dot) < self.stabilization_velocity_threshold:
            self.stable_count += 1
        else:
            self.stable_count = 0
            
        if self.stable_count > 10:
            self.stabilization_phase = True
            
        # Clip to valid range
        action = np.clip(action, -self.max_torque, self.max_torque)
        
        return np.array([action])