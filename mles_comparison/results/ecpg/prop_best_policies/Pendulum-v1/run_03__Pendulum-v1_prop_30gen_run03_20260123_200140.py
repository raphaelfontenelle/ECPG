import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp = 30.0
        self.kd = 8.0
        self.ki = 0.02
        self.integral = 0.0
        self.prev_error = 0.0
        self.integration_limit = 15.0
        self.swingup_threshold = 0.5
        self.gravity_compensation_strength = 2.5
        self.stable_region = 0.1
        self.stability_gain = 1.2
        self.max_torque = 2.0
        self.min_torque = -2.0
        self.swingup_gain = 4.0
        self.damping_gain = 0.8
        self.anti_windup = 0.03
        self.theta_threshold = 0.1
        self.omega_threshold = 0.1
        self.stabilization_gain = 1.8
        self.omega_limit = 5.0
        self.theta_limit = 0.2
        self.torque_reduction_factor = 0.25
        self.stability_threshold = 0.03
        self.stability_damping = 0.15
        self.swingup_phase = 0
        self.swingup_counter = 0
        self.max_swingup_steps = 50
        self.swingup_target = 0.0
        self.reference_theta = 0.0
        self.reference_theta_dot = 0.0
        self.trajectory_tracking = True
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        # Calculate theta from cos and sin
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Determine swingup phase
        if abs(theta) > np.pi * 0.8 and self.swingup_counter < self.max_swingup_steps:
            self.swingup_phase = 1
        elif self.swingup_counter >= self.max_swingup_steps:
            self.swingup_phase = 2
        
        # Desired theta is 0 (upright position)
        error = self.reference_theta - theta
        
        # Integral term with anti-windup
        self.integral += error * 0.01
        self.integral = np.clip(self.integral, -self.integration_limit, self.integration_limit)
        
        # PD control with integral
        action = self.kp * error + self.ki * self.integral - self.kd * theta_dot
        
        # Clip to valid range
        action = np.clip(action, self.min_torque, self.max_torque)
        
        # Swing-up strategy: apply strong torque when pendulum is horizontal
        if abs(theta) > np.pi * self.swingup_threshold:
            # Apply torque in direction of angular velocity to swing up
            torque_direction = np.sign(theta_dot) if abs(theta_dot) > 0.1 else np.sign(theta)
            action += torque_direction * self.swingup_gain
            
        # Apply gravity compensation when near vertical
        if abs(theta) < 0.15:
            gravity_compensation = -self.gravity_compensation_strength * np.sin(theta)
            action += gravity_compensation
            
        # Stabilization for small deviations
        if abs(theta) > self.theta_threshold and abs(theta) < np.pi * 0.5:
            stability_correction = self.stability_gain * np.sign(theta) * (abs(theta) - self.theta_threshold)
            action += stability_correction
            
        # Fine stabilization near upright position
        if abs(theta) < 0.1 and abs(theta_dot) < 0.1:
            action *= 0.95
            
        # Additional damping when near vertical
        if abs(theta) < self.stable_region:
            action *= self.torque_reduction_factor
            
        # Prevent large torque when pendulum is upside down
        if abs(theta) > np.pi * 0.8:
            action *= self.torque_reduction_factor
            
        # Continuous stabilization near upright
        if abs(theta) < self.stability_threshold:
            # Add small corrective torque based on angular velocity
            velocity_correction = -self.stability_damping * theta_dot
            action += velocity_correction
            
        # Limit torque based on angular velocity
        if abs(theta_dot) > self.omega_limit:
            action *= (self.omega_limit / abs(theta_dot))
            
        # Ensure action remains within bounds
        action = np.clip(action, self.min_torque, self.max_torque)
        
        # Increment swingup counter
        self.swingup_counter += 1
        
        return np.array([action])