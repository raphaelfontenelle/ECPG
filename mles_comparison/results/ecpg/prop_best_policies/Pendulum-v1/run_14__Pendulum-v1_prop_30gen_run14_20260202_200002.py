import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp = 35.0
        self.kd = 10.0
        self.ki = 0.01
        self.integral_theta = 0.0
        self.prev_theta = 0.0
        self.prev_time = 0.0
        self.prev_action = 0.0
        self.swingup_phase = True
        self.swingup_threshold = 0.2
        self.stable_threshold = 0.001
        self.stable_counter = 0
        self.max_torque = 2.0
        self.gravity_compensation = 0.0
        self.torque_history = []
        self.history_length = 5
        self.swingup_gain = 2.0
        self.stabilization_gain = 1.0
        self.damping_factor = 0.3
        self.stabilize_gain = 0.3
        self.overshoot_reduction = 0.2
        self.adaptive_kp = 30.0
        self.adaptive_kd = 10.0
        self.stable_zone = 0.002
        self.max_velocity = 1.0
        self.min_stable_time = 2
        self.stable_time = 0
        self.stable_target = 0.0
        self.stable_tolerance = 0.002
        self.damping_threshold = 0.01
        self.damping_strength = 0.15
        self.swingup_start_angle = 0.25
        self.swingup_max_angle = 0.8
        self.stabilization_start_angle = 0.15
        self.stabilization_max_angle = 0.03
        self.min_stable_duration = 4
        self.stable_count = 0
        self.last_theta = 0.0
        self.swingup_phase = True
        self.stable_zone = 0.002
        self.stable_time = 0
        self.min_stable_time = 2
        self.stable_counter = 0
        self.max_torque = 2.0
        self.damping_factor = 0.3
        self.integral_theta = 0.0
        self.prev_theta = 0.0
        self.prev_action = 0.0
        self.torque_history = []
        self.history_length = 5
        self.kp = 35.0
        self.kd = 10.0
        self.ki = 0.01
        
    def __call__(self, state):
        # Extract state components
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        # Calculate theta from cos and sin
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Determine if we're in swingup phase
        if abs(theta) < self.swingup_threshold:
            self.swingup_phase = False
            
        # Desired theta is 0 (upright position)
        error = self.stable_target - theta
        
        # Add integral term for better control
        self.integral_theta += error * 0.01  # Assuming 100 steps per second
        
        # PID control
        action = self.kp * error + self.ki * self.integral_theta - self.kd * theta_dot
        
        # Swing-up logic: apply extra torque when near horizontal
        if abs(theta) > 1.0:
            action += self.swingup_gain * np.sign(theta)
            
        # Additional swing-up logic: push toward upright when near bottom
        if abs(theta) > 0.3 and abs(theta_dot) < 0.1:
            action += 0.3 * np.sign(theta)
            
        # Stabilization logic: reduce oscillations when near upright
        if abs(theta) < self.stable_threshold and abs(theta_dot) < 0.01:
            self.stable_counter += 1
            if self.stable_counter > 2:
                action += -0.1 * theta_dot
        else:
            self.stable_counter = 0
            
        # Prevent oscillation around vertical axis
        if abs(theta) < 0.001 and abs(theta_dot) > 0.03:
            action -= 0.1 * np.sign(theta_dot)
            
        # Ensure torque is sufficient to overcome gravity when pendulum is near bottom
        if abs(theta) > 0.2 and abs(theta_dot) < 0.03:
            action += 0.3 * np.sign(theta)
            
        # Switch torque direction when crossing vertical to initiate swingup
        if abs(theta) > 1.1 and np.sign(theta) * np.sign(theta_dot) > 0:
            action = -action * 0.15
            
        # Sustain small corrective torque for stabilization after swingup
        if not self.swingup_phase and abs(theta) < 0.03:
            action += -0.05 * theta_dot
            
        # Add gravity compensation
        gravity_compensation = 0.25 * np.sin(theta)
        action += gravity_compensation
        
        # Add damping to prevent oscillations
        if abs(theta) < 0.008 and abs(theta_dot) > 0.01:
            action -= 0.15 * theta_dot
            
        # Adaptive control based on recent actions
        if len(self.torque_history) >= self.history_length:
            recent_actions = np.array(self.torque_history[-self.history_length:])
            action_mean = np.mean(recent_actions)
            action_std = np.std(recent_actions)
            if action_std > 0.1 and abs(theta) > 0.1:
                action += 0.08 * (action_mean - action)
                
        # Reduce torque near vertical to avoid overshoot
        if abs(theta) < 0.03 and abs(theta_dot) > 0.15:
            action *= self.overshoot_reduction
            
        # Velocity-dependent damping
        if abs(theta_dot) > 0.4:
            action -= self.damping_factor * theta_dot
            
        # Stabilize near vertical position
        if abs(theta) < self.stable_zone:
            self.stable_time += 1
            if self.stable_time > self.min_stable_time:
                action += -0.15 * theta_dot
        else:
            self.stable_time = 0
            
        # Apply damping when near stable position
        if abs(theta) < self.damping_threshold:
            action -= self.damping_strength * theta_dot
            
        # Stabilization after swingup
        if not self.swingup_phase:
            # Increase stabilization gain
            action += -0.3 * theta_dot
            
            # Additional stabilization for small angles
            if abs(theta) < 0.03:
                self.stable_count += 1
                if self.stable_count > 5:
                    action += -0.25 * theta_dot
            else:
                self.stable_count = 0
                
        # Limit action magnitude
        action = np.clip(action, -self.max_torque, self.max_torque)
        
        # Update torque history
        self.torque_history.append(action)
        if len(self.torque_history) > self.history_length:
            self.torque_history.pop(0)
            
        return np.array([action])