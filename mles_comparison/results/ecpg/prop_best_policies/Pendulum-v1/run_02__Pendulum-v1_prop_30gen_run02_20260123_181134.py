import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.max_torque = 2.0
        self.kp_swing = 180.0
        self.kd_swing = 50.0
        self.kp_stable = 250.0
        self.kd_stable = 70.0
        self.ki = 0.3
        self.integral_theta = 0.0
        self.integral_theta_dot = 0.0
        self.integral_limit = 30.0
        self.swing_up_threshold = 0.97
        self.stable_zone = 0.001
        self.damping_factor = 0.7
        self.feedforward_gain = 1.5
        self.overshoot_reduction = 0.3
        self.stable_damping = 0.25
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.torque_history = []
        self.torque_limit = 4
        self.target_theta = 0.0
        self.target_theta_dot = 0.0
        self.stabilize_phase = False
        self.swing_up_done = False
        self.swing_up_start = False
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Determine if we're near upright position
        is_upright = abs(cos_theta) > self.swing_up_threshold
        
        # Calculate errors
        theta_error = self.target_theta - theta
        theta_dot_error = self.target_theta_dot - theta_dot
        
        # PD control with integral term
        kp = self.kp_stable if is_upright else self.kp_swing
        kd = self.kd_stable if is_upright else self.kd_swing
        
        # Add integral term for steady-state error reduction
        self.integral_theta += theta_error * 0.01
        self.integral_theta_dot += theta_dot_error * 0.01
        
        # Anti-windup
        self.integral_theta = np.clip(self.integral_theta, -self.integral_limit, self.integral_limit)
        self.integral_theta_dot = np.clip(self.integral_theta_dot, -self.integral_limit, self.integral_limit)
        
        # PID control
        action = kp * theta_error + kd * theta_dot_error + self.ki * self.integral_theta
        
        # Apply additional torque to swing up when far from upright
        if not is_upright:
            # Apply torque to accelerate swing
            additional_torque = 6.0 * (1.0 - abs(cos_theta))
            action += additional_torque
            
            # Ensure torque is applied in correct direction to swing up
            if theta_dot > 0:
                action = max(action, 0.0)
            else:
                action = min(action, 0.0)
                
            # Apply feedforward term for better swing-up
            feedforward_torque = self.feedforward_gain * np.sin(theta) * theta_dot * theta_dot
            action += feedforward_torque
            
            # Force upward swing when pendulum is horizontal
            if abs(sin_theta) < 0.1 and abs(cos_theta) < 0.1:
                action = np.sign(theta) * 2.0
                
        # Add damping to prevent oscillation
        action -= self.damping_factor * theta_dot
        
        # Reduce gain when approaching upright to prevent overshoot
        if is_upright and abs(theta_dot) > 0.2:
            action *= self.overshoot_reduction
            
        # Prevent oscillation near upright
        if is_upright and abs(theta) < self.stable_zone:
            action *= self.stable_damping
            
        # Add damping when near upright
        if is_upright:
            action -= self.stable_damping * theta_dot
            
        # Apply maximum torque constraint
        action = np.clip(action, -self.max_torque, self.max_torque)
        
        # Apply torque limiting for stability
        self.torque_history.append(action)
        if len(self.torque_history) > self.torque_limit:
            self.torque_history.pop(0)
            
        # Adaptive control based on recent torque behavior
        if len(self.torque_history) >= 3:
            recent_avg = np.mean(self.torque_history[-3:])
            if abs(recent_avg) < 0.1 and abs(theta) > 0.5:
                action += np.sign(theta) * 0.6
                
        # Smooth transitions by reducing torque near upright
        if is_upright and abs(theta) < 0.1:
            action *= 0.6
            
        # Reduce torque near upright to prevent oscillations
        if is_upright and abs(theta) < 0.05:
            action *= 0.15
            
        return np.array([action])