import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.max_torque = 2.0
        self.kp = 40.0
        self.kd = 12.0
        self.ki = 0.3
        self.swing_up_kp = 70.0
        self.swing_up_kd = 25.0
        self.damping_factor = 0.4
        self.threshold_vertical = 0.97
        self.threshold_critical = 0.995
        self.integral_term = 0.0
        self.prev_error = 0.0
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.swing_up_phase = True
        self.stable_count = 0
        self.target_theta = 0.0
        self.swing_up_threshold = 0.4
        self.damping_threshold = 0.93
        self.swing_up_target = 0.0
        self.integral_reset_threshold = 0.03
        self.max_integral = 3.0
        self.stable_threshold = 0.9995
        self.stable_window = 10
        self.stable_counter = 0
        self.prev_action = 0.0
        self.integration_enabled = True
        self.swing_up_gain = 1.3
        self.stabilization_gain = 1.2
        self.min_torque = 0.12
        self.max_torque_limit = 1.7
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Determine swing-up phase based on angle
        if abs(cos_theta) < self.swing_up_threshold:
            self.swing_up_phase = True
        else:
            self.swing_up_phase = False
            
        error = self.target_theta - theta
        
        # Swing-up phase: apply torque to move towards vertical
        if self.swing_up_phase:
            # Use energy-based control for swing-up
            torque_direction = np.sign(theta_dot) if theta_dot != 0 else np.sign(cos_theta)
            if abs(cos_theta) < 0.25:
                # Stronger control when pendulum is near horizontal
                action = torque_direction * self.swing_up_kp * abs(error) + self.swing_up_kd * theta_dot
            else:
                # Weaker control when pendulum is near vertical
                action = torque_direction * self.swing_up_kp * abs(error) + self.swing_up_kd * theta_dot
        else:
            # Stabilization phase: use PID control to maintain vertical position
            action = self.kp * error - self.kd * theta_dot
            
        # Add integral term for steady-state error
        if self.integration_enabled and abs(error) < self.integral_reset_threshold:
            self.integral_term += self.ki * error * 0.01
            self.integral_term = np.clip(self.integral_term, -self.max_integral, self.max_integral)
        else:
            self.integral_term = 0.0
            
        action += self.integral_term
        
        # Add derivative term for damping
        derivative = (error - self.prev_error) * 0.02
        action -= derivative
        self.prev_error = error
        
        # Apply damping when approaching vertical
        if abs(cos_theta) > self.damping_threshold:
            action *= self.damping_factor
            
        # Reduce torque when near critical angle
        if abs(cos_theta) > self.threshold_critical:
            action *= 0.3
            
        # Additional damping for high angular velocity
        if abs(theta_dot) > 7.0:
            action *= 0.3
            
        # Dead zone near vertical to prevent oscillation
        if abs(cos_theta) > self.stable_threshold:
            if abs(theta_dot) < 0.01:
                action = 0.0
            else:
                action = -0.12 * np.sign(theta_dot)
                
        # Ensure action is within bounds
        action = np.clip(action, -self.max_torque, self.max_torque)
        
        # Add some smoothing to prevent abrupt changes
        action = 0.7 * action + 0.3 * self.prev_action
        self.prev_action = action
        
        # Adjust gains dynamically based on performance
        if not self.swing_up_phase:
            # Increase stabilization gain if we're close to upright
            if abs(cos_theta) > 0.997:
                self.stabilization_gain = 1.8
            else:
                self.stabilization_gain = 1.2
                
            # Apply dynamic gain adjustment
            action *= self.stabilization_gain
            
        # Apply minimum torque to ensure control
        if abs(action) < self.min_torque and not self.swing_up_phase:
            action = np.sign(action) * self.min_torque
            
        # Limit maximum torque to prevent instability
        action = np.clip(action, -self.max_torque_limit, self.max_torque_limit)
        
        return np.full(self.action_dims, action)