import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp = 30.0
        self.kd = 3.0
        self.ki = 0.003
        self.integral_error = 0.0
        self.prev_error = 0.0
        self.max_torque = 2.0
        self.swingup_threshold = 0.15
        self.gravity_compensation = 2.2
        self.stable_zone = 0.003
        self.stable_velocity = 0.003
        self.torque_reduction_factor = 0.35
        self.stabilization_gain = 0.9
        self.overshoot_reduction = 0.4
        self.oscillation_damping = 0.4
        self.swingup_gain = 15.0
        self.momentum_threshold = 0.35
        self.momentum_gain = 3.0
        self.swingup_counter = 0
        self.stable_counter = 0
        self.stable_duration = 0
        self.torque_history = []
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.integral_threshold = 7.0
        self.stabilization_threshold = 0.015
        self.velocity_damping = 0.015
        self.angle_damping = 0.008
        self.swingup_start_angle = 0.35
        self.swingup_target_angle = 0.008
        self.swingup_max_torque = 1.95
        self.stabilization_max_torque = 0.7
        self.torque_scale = 1.2
        self.swingup_active = False
        self.stable_threshold = 6
        self.prev_action = 0.0
        self.last_flip_time = 0
        self.flip_interval = 8
        self.swingup_phase = 0
        self.last_theta = 0.0
        self.last_theta_dot = 0.0
        self.stable_start_time = 0
        self.is_stable = False
        self.damping_factor = 0.05
        self.stabilize_zone = 0.05
        self.stabilize_vel = 0.1

    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Determine swingup phase
        if abs(theta) > np.pi/2 - 0.1:
            self.swingup_phase = 1  # Swinging down
        elif abs(theta) < 0.1 and abs(theta_dot) < 0.1:
            self.swingup_phase = 2  # Stable upright
        else:
            self.swingup_phase = 0  # Horizontal or in motion

        # Desired theta is 0 (upright position)
        error = 0.0 - theta
        
        # Add integral term for steady-state error correction
        self.integral_error += error * 0.01  # dt = 0.01
        self.integral_error = np.clip(self.integral_error, -self.integral_threshold, self.integral_threshold)
        
        # Derivative term with smoothing
        derivative_error = (error - self.prev_error) / 0.01
        self.prev_error = error
        
        # PD + integral control
        action = self.kp * error + self.kd * derivative_error + self.ki * self.integral_error
        
        # Swing-up strategy: apply extra torque when pendulum is near horizontal
        if abs(theta) > self.swingup_start_angle:
            # Apply torque to swing up
            torque_direction = np.sign(theta_dot) if abs(theta_dot) > 0.1 else np.sign(theta)
            action += self.swingup_gain * torque_direction * (1.0 - abs(theta) / (np.pi/2))
            self.swingup_active = True
            self.swingup_counter += 1
        else:
            self.swingup_counter = 0
            
        # Gravity compensation
        gravity_torque = -self.gravity_compensation * np.sin(theta)
        action += gravity_torque
        
        # Momentum-based control for upward motion
        if self.swingup_active and abs(theta) < np.pi/2:
            if abs(theta_dot) > self.momentum_threshold:
                momentum_torque = self.momentum_gain * np.sign(theta_dot) * (1.0 - abs(theta) / (np.pi/2))
                action += momentum_torque
            else:
                pass
                
        # Apply damping when near upright position
        if abs(theta) < self.swingup_threshold:
            action *= (1.0 - abs(theta_dot) * 0.025)
            
        # Reverse torque direction when rod is horizontal to initiate swingup
        if abs(theta) > np.pi/2 - 0.1:
            action = -action
            
        # Scale torque based on angle to provide more aggressive control when near vertical
        angle_scale = 1.0 + abs(theta) * 0.45
        action *= angle_scale
        
        # Reduce torque gradually when near stable upright position
        if abs(theta) < self.stable_zone and abs(theta_dot) < self.stable_velocity:
            action *= self.torque_reduction_factor
            self.stable_counter += 1
        else:
            self.stable_counter = 0
            
        # Additional stabilization when near upright
        if abs(theta) < self.stabilization_threshold and abs(theta_dot) < self.stabilization_threshold:
            action *= self.stabilization_gain
            
        # Reduce action magnitude to prevent overshoot
        if abs(theta) < 0.1 and abs(theta_dot) > 0.35:
            action *= self.overshoot_reduction
            
        # Oscillation damping
        if abs(theta_dot) > 0.7:
            action *= self.oscillation_damping
            
        # Velocity damping near vertical
        if abs(theta) < 0.05:
            action -= self.velocity_damping * theta_dot
            
        # Angle damping near vertical
        if abs(theta) < 0.05:
            action -= self.angle_damping * theta
            
        # Stabilization for long-term maintenance
        if abs(theta) < self.stable_zone and abs(theta_dot) < self.stable_velocity:
            self.stable_duration += 1
            if self.stable_duration > self.stable_threshold:
                # Apply small corrective torques to maintain stability
                action += -0.4 * theta - 0.08 * theta_dot
        else:
            self.stable_duration = 0
            
        # Clip to valid range
        action = np.clip(action, -self.max_torque, self.max_torque)
        
        # Apply simple momentum-based swing-up control
        if abs(theta) > np.pi/4 and abs(theta_dot) < 0.3:
            # Apply corrective torque to move toward upright
            action += np.sign(theta) * 1.4
            
        # Reduce torque when approaching upright to avoid overshoot
        if abs(theta) < 0.05 and abs(theta_dot) > 0.05:
            action *= 0.22
            
        # Ensure consistent swing-up behavior
        if abs(theta) < np.pi/2 and abs(theta_dot) < 0.1:
            # Apply small torque to keep swinging
            action += np.sign(theta) * 0.22
            
        # Adaptive damping based on recent action history
        if len(self.torque_history) > 2:
            recent_actions = self.torque_history[-3:]
            if abs(np.std(recent_actions)) < 0.015 and abs(action) > 0.2:
                action *= 0.72
                
        # Add small oscillation to prevent perfect stability
        if abs(theta) < 0.001 and abs(theta_dot) < 0.001 and len(self.torque_history) > 10:
            action += np.random.uniform(-0.008, 0.008)
            
        # Update torque history
        self.torque_history.append(action)
        if len(self.torque_history) > 100:
            self.torque_history.pop(0)
            
        # Enhanced damping near vertical for stabilization
        if abs(theta) < self.stabilize_zone and abs(theta_dot) > self.stabilize_vel:
            action -= 0.5 * theta_dot
            
        return np.array([action])