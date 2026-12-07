import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp = 35.0
        self.kd = 10.0
        self.ki = 0.08
        self.integral_error = 0.0
        self.prev_theta = 0.0
        self.prev_time = 0.0
        self.swingup_done = False
        self.target_theta = 0.0
        self.prev_action = 0.0
        self.swingup_threshold = 0.015
        self.stabilization_threshold = 0.0025
        self.torque_limit = 2.0
        self.integration_limit = 5.0
        self.feedforward_gain = 0.45
        self.stabilization_gain = 0.25
        self.min_angle_for_torque = 0.11
        self.max_angle_for_torque = 0.85
        self.min_velocity_for_torque = 0.06
        self.max_velocity_for_torque = 1.8
        self.stability_check_interval = 1
        self.stability_counter = 0
        self.stability_threshold = 0.0012
        self.prev_theta_dot = 0.0
        self.prev_theta_error = 0.0
        self.swingup_phase = True
        self.stabilization_phase = False
        self.stable_counter = 0
        self.max_stable_steps = 45
        self.swingup_gain = 4.0
        self.overshoot_reduction = 0.3
        self.damping_factor = 0.75
        self.gravity_compensation = 0.55
        self.max_theta = 0.0
        self.min_theta = 0.0
        self.swingup_counter = 0
        self.max_swingup_steps = 95
        self.stabilize_gain = 2.4
        self.swingup_target = 0.0
        self.anti_windup = 0.025
        self.min_stabilize_angle = 0.025
        self.stabilization_gain = 0.25
        self.max_stable_steps = 45
        self.max_swingup_steps = 95
        self.kp = 36.0
        self.kd = 10.5
        self.ki = 0.085
        self.integration_limit = 5.2
        self.stability_threshold = 0.0013
        self.stability_check_interval = 1
        self.stabilize_gain = 2.3
        self.gravity_compensation = 0.52
        self.overshoot_reduction = 0.32
        self.damping_factor = 0.72
        self.feedforward_gain = 0.47
        self.min_angle_for_torque = 0.112
        self.max_angle_for_torque = 0.87
        self.min_velocity_for_torque = 0.062
        self.max_velocity_for_torque = 1.82
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.prev_action = 0.0
        self.swingup_target = 0.0
        self.stable_counter = 0
        self.swingup_counter = 0
        self.swingup_phase = True
        self.stabilization_phase = False
        self.target_theta = 0.0
        self.integral_error = 0.0
        self.prev_time = 0.0

    def __call__(self, state):
        # Extract state components
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        # Calculate theta from cos and sin
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Determine if we're in swingup phase or stabilization phase
        if self.swingup_phase:
            # Swingup phase: apply torque to move toward upright
            if abs(theta) > 0.2:  # If far from upright, swing up
                # Apply torque in direction that reduces angle
                if theta < 0:
                    torque_direction = 1.0
                else:
                    torque_direction = -1.0
                action = self.swingup_gain * torque_direction
                
                # Check if we've reached upright position
                if abs(theta) < self.swingup_threshold and abs(theta_dot) < 0.1:
                    self.swingup_phase = False
                    self.stabilization_phase = True
                    self.stable_counter = 0
            else:
                # Near upright, switch to stabilization
                self.swingup_phase = False
                self.stabilization_phase = True
                self.stable_counter = 0
                error = self.target_theta - theta
                self.integral_error += error * 0.05
                self.integral_error = np.clip(self.integral_error, -self.integration_limit, self.integration_limit)
                action = self.kp * error + self.ki * self.integral_error - self.kd * theta_dot
        else:
            # Stabilization phase: keep pendulum upright
            error = self.target_theta - theta
            self.integral_error += error * 0.05
            self.integral_error = np.clip(self.integral_error, -self.integration_limit, self.integration_limit)
            action = self.kp * error + self.ki * self.integral_error - self.kd * theta_dot
            
        # Add a small feedforward term to help with swingup
        feedforward = self.feedforward_gain * np.sign(theta_dot) * np.abs(theta_dot)**0.5
        action += feedforward
        
        # Reduce torque when near vertical to prevent overshooting
        if abs(theta) < self.stabilization_threshold:
            action *= self.stabilization_gain
            
        # Apply damping based on velocity to reduce oscillations
        if abs(theta) > 0.2:
            damping = self.damping_factor * np.sign(theta_dot) * abs(theta_dot)
            action -= damping
            
        # Apply torque only when moving away from vertical to prevent full arcs
        if abs(theta) > self.min_angle_for_torque:
            if (theta > 0 and theta_dot > 0) or (theta < 0 and theta_dot < 0):
                action = 0.0
                
        # Add corrective torque for stability
        if self.stability_counter % self.stability_check_interval == 0:
            theta_error = abs(self.target_theta - theta)
            if theta_error > self.stability_threshold:
                correction = 0.5 * np.sign(theta) * (theta_error ** 0.5)
                action += correction
                
        # Increase torque when angle is small to counteract gravity
        if abs(theta) < 0.1:
            action += self.gravity_compensation * np.sign(theta)
            
        # Reduce torque magnitude when near upright to prevent overshoot
        if abs(theta) < 0.2:
            action *= (1 - self.overshoot_reduction * abs(theta))
            
        # Apply torque limit
        action = np.clip(action, -self.torque_limit, self.torque_limit)
        
        # Update counters
        self.stability_counter += 1
        
        # Return as array with correct dimensions
        return np.full(self.action_dims, action)