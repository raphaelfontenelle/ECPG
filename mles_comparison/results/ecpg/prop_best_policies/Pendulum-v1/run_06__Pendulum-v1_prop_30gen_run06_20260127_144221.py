import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp = 30.0
        self.kd = 8.0
        self.ki = 1.5
        self.max_torque = 2.0
        self.g = 9.81
        self.l = 1.0
        self.swing_up_gain = 5.0
        self.stabilize_gain = 2.0
        self.integral_error = 0.0
        self.prev_theta = 0.0
        self.prev_time = 0.0
        self.target_angle = 0.0
        self.stable_zone = 0.01
        self.swing_up_threshold = np.pi / 3
        self.overshoot_threshold = 0.02
        self.damping_factor = 0.9
        self.prev_action = 0.0
        self.prev_error = 0.0
        self.torque_history = []
        self.max_history = 5
        self.swing_up_phase = True
        self.stabilize_phase = False
        self.phase_transition_time = 0.0
        self.max_phase_time = 10.0
        self.prev_theta_dot = 0.0
        self.theta_dot_integral = 0.0
        self.integral_theta_dot = 0.0
        self.swing_up_counter = 0
        self.swing_up_max = 100
        self.oscillation_amplitude = 0.0
        self.oscillation_frequency = 0.0
        self.stabilization_start = 0.0
        self.stabilization_end = 0.0
        self.stabilization_duration = 0.0
        self.oscillation_counter = 0
        self.oscillation_max = 50
        self.oscillation_active = False
        self.swing_up_start_time = 0.0
        self.stable_counter = 0
        self.stable_threshold = 5
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        theta = np.arctan2(sin_theta, cos_theta)
        
        error = self.target_angle - theta
        
        # PD control
        action = self.kp * error - self.kd * theta_dot
        
        # Swing-up assistance
        if np.abs(theta) > self.swing_up_threshold:
            self.swing_up_phase = True
            self.stabilize_phase = False
            swing_up_torque = self.swing_up_gain * np.sin(theta)
            action += swing_up_torque
            self.swing_up_counter += 1
        else:
            self.swing_up_counter = 0
            
        # Stabilization near upright
        if np.abs(theta) < self.stable_zone:
            self.swing_up_phase = False
            self.stabilize_phase = True
            action -= self.damping_factor * theta_dot
            self.stable_counter += 1
        else:
            self.stable_counter = 0
            
        # Integral term
        self.integral_error += error * 0.01
        action += self.ki * self.integral_error
        
        # Prevent overshoot based on velocity
        if np.abs(theta_dot) > 2.0:
            action *= (1.0 - 0.2 * np.tanh(np.abs(theta_dot) / 2.0))
        
        # Reverse torque when approaching vertical to prevent overshoot
        if np.abs(theta) > self.overshoot_threshold and np.sign(theta) == np.sign(theta_dot):
            action *= -0.6
            
        # Corrective torque to maintain balance
        if np.abs(theta) < self.stable_zone:
            action += 0.3 * theta_dot
            
        # Feedforward term
        feedforward = self.stabilize_gain * np.sin(theta)
        action += feedforward
        
        # Add damping based on angular velocity
        if np.abs(theta_dot) > 0.5:
            action -= 0.1 * np.sign(theta_dot) * np.abs(theta_dot)
        
        # Integral term for angular velocity
        self.integral_theta_dot += theta_dot * 0.01
        action += 0.05 * self.integral_theta_dot
        
        # Introduce small oscillations for better swing-up
        if self.swing_up_phase and self.swing_up_counter > 10:
            oscillation_torque = 0.15 * np.sin(2 * np.pi * self.swing_up_counter * 0.1)
            action += oscillation_torque
            
        # Ensure action is within bounds
        action = np.clip(action, -self.max_torque, self.max_torque)
        
        # Add a small constant torque to help overcome gravity during swing-up
        if self.swing_up_phase and np.abs(theta) > np.pi / 4:
            action += 0.1
            
        return np.array([action])