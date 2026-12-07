import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp = 38.0
        self.kd = 11.0
        self.ki = 0.28
        self.integral_error = 0.0
        self.prev_theta = 0.0
        self.prev_time = 0.0
        self.swingup_phase = 0
        self.swingup_threshold = 0.32
        self.stable_count = 0
        self.stable_threshold = 40
        self.max_torque = 2.0
        self.min_torque = -2.0
        self.torque_scaling = 1.0
        self.swingup_target = 0.0
        self.angle_tolerance = 0.01
        self.velocity_tolerance = 0.018
        self.prev_action = 0.0
        self.stable_start_time = 0
        self.is_stable = False
        self.swingup_start_time = 0
        self.total_time = 0
        self.swingup_gain = 2.0
        self.stabilize_gain = 1.4
        self.prev_theta_dot = 0.0
        self.prev_theta = 0.0
        self.swingup_threshold = 0.32
        self.stable_threshold = 40
        self.min_stable_time = 40
        self.stable_start_time = 0
        self.is_stable = False
        self.last_action = 0.0
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.integral_error = 0.0
        self.swingup_phase = 0
        self.kp = 38.0
        self.kd = 11.0
        self.ki = 0.28
        self.max_torque = 2.0
        self.min_torque = -2.0
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.integral_error = 0.0
        self.swingup_phase = 0
        self.kp = 38.0
        self.kd = 11.0
        self.ki = 0.28
        self.max_torque = 2.0
        self.min_torque = -2.0
        self.swingup_threshold = 0.32
        self.stable_threshold = 40
        self.stable_count = 0
        self.is_stable = False
        self.prev_action = 0.0
        self.torque_scaling = 1.0
        self.angle_tolerance = 0.01
        self.velocity_tolerance = 0.018
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Swing-up detection
        if abs(theta) < self.swingup_threshold:
            self.swingup_phase = 1
        else:
            self.swingup_phase = 0
            
        error = -theta
        
        # Integral term
        self.integral_error += error * 0.03
        self.integral_error = np.clip(self.integral_error, -5.5, 5.5)
        
        # PD control with adaptive gain
        action = self.kp * error + self.ki * self.integral_error - self.kd * theta_dot
        
        # Adaptive torque scaling based on phase and state
        if self.swingup_phase == 0:
            # Swing-up phase - apply more aggressive torque to swing up
            if abs(theta) < 0.25:
                action *= 2.5
            elif abs(theta) < 0.5:
                action *= 1.7
            else:
                action *= 1.3
                
        else:
            # Stabilization phase
            if abs(theta) < 0.01:
                action *= 0.3
            elif abs(theta) < 0.04:
                action *= 0.45
            else:
                action *= 0.6
                
            # Velocity-based damping
            if abs(theta_dot) > 1.8:
                action *= 0.35
                
            # Angle-based damping
            if abs(theta) > 0.18:
                action *= 0.55
                
        # Apply torque limits
        action = np.clip(action, self.min_torque, self.max_torque)
        
        # Directional damping - ensure we're moving toward upright
        if abs(theta) > 0.5 and theta_dot * theta > 0:
            # If we're far from upright and moving in the wrong direction, apply corrective torque
            action += 1.2 * np.sign(theta) * np.abs(theta_dot)
            
        # Angle constraint handling
        if abs(cos_theta) < 0.1:
            if theta > 0:
                action = max(action, 0.0)
            else:
                action = min(action, 0.0)
                
        # Add small corrective torque to prevent oscillation
        if abs(theta) < 0.01 and abs(theta_dot) < 0.01:
            # Small corrective action to keep it balanced
            action += 0.12 * np.sign(theta)
            
        # Final clipping
        action = np.clip(action, self.min_torque, self.max_torque)
        
        # Additional stabilization for upright position
        if self.swingup_phase == 1:
            # If we're near upright position and stable for a while
            if abs(theta) < 0.005 and abs(theta_dot) < 0.01 and self.stable_count > 40:
                # Apply strong stabilization
                action = -self.kp * theta - self.kd * theta_dot
                action = np.clip(action, self.min_torque, self.max_torque)
                
        # Ensure we're actually swinging up, not falling down
        if self.swingup_phase == 0:
            # If we're near horizontal and moving downward, apply more torque to swing up
            if abs(theta) < 0.05 and theta_dot > 0.3:
                action = max(action, 0.0)
            elif abs(theta) < 0.05 and theta_dot < -0.3:
                action = min(action, 0.0)
                
        # Special handling for swing-up phase
        if self.swingup_phase == 0:
            # Increase torque magnitude when pendulum is near horizontal
            if abs(theta) < 0.05:
                action *= 2.5
            # Apply corrective torque when moving in wrong direction
            if theta_dot * theta > 0:
                action += 0.8 * np.sign(theta)
                
        # Ensure sufficient torque for swing-up
        if self.swingup_phase == 0 and abs(theta) > 0.1:
            # Apply minimum torque when far from upright
            if abs(action) < 0.5:
                action = np.sign(action) * 0.5
                
        # Add a small stabilization term to prevent abrupt stops
        if self.swingup_phase == 1:
            action += -0.12 * theta_dot
            
        # Force swing-up behavior at start
        if abs(theta) > 0.65 and abs(theta_dot) < 0.3:
            action = np.sign(theta) * 1.8
            
        return np.array([action])