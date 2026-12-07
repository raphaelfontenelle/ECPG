import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.target_theta = 0.0
        self.kp = 50.0
        self.kd = 15.0
        self.ki = 0.01
        self.integral_error = 0.0
        self.prev_error = 0.0
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.reset_count = 0
        self.stable_count = 0
        self.stable_threshold = 10
        self.max_torque = 2.0
        self.min_torque = -2.0
        self.damping_factor = 0.5
        self.swingup_threshold = 0.5
        self.swingup_gain = 60.0
        self.peak_torque = 0.0
        self.torque_history = []
        self.swingup_phase = True
        self.stable_phase = False
        self.stable_start_time = 0
        self.max_stable_time = 40
        self.exploration_noise = 0.001
        self.stable_tolerance = 0.02
        self.velocity_tolerance = 0.02
        self.max_velocity = 8.0
        self.min_velocity = -8.0
        self.max_angle = 1.0
        self.min_angle = -1.0
        self.swingup_counter = 0
        self.swingup_threshold_reached = False
        self.stable_counter = 0
        self.angle_integral = 0.0
        self.velocity_integral = 0.0
        self.prev_angle_error = 0.0
        self.prev_velocity_error = 0.0
        self.adaptive_kp = 50.0
        self.adaptive_kd = 15.0
        self.adaptive_ki = 0.01
        self.stable_window = 5
        self.stable_buffer = []
        self.prev_torque = 0.0
        self.torque_change_threshold = 0.05
        self.min_stable_time = 5
        self.stable_start = 0
        self.is_stable = False
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Detect swingup phase
        if cos_theta > self.swingup_threshold:
            self.swingup_threshold_reached = True
            self.swingup_counter += 1
            
            # Apply strong torque to swing up with gradual increase
            torque = self.swingup_gain * (self.target_theta - theta)
            # Add damping
            torque -= self.kd * theta_dot
            
            # Gradual torque increase to prevent overshoot
            if abs(theta) < 0.25:
                torque *= 0.3
            elif abs(theta) < 0.6:
                torque *= 0.5
            
            # Limit torque during swingup
            torque = np.clip(torque, -2.0, 2.0)
            
            self.swingup_phase = True
            self.stable_phase = False
        else:
            self.swingup_counter = 0
            # Use PID for stabilization
            error = self.target_theta - theta
            self.angle_integral += error * 0.01
            self.angle_integral = np.clip(self.angle_integral, -1.0, 1.0)
            
            derivative = theta_dot
            if self.prev_theta_dot != 0:
                derivative = (theta_dot - self.prev_theta_dot) / 0.01
                
            torque = self.kp * error + self.kd * derivative + self.ki * self.angle_integral
            
            # Reduce torque near upright position
            if abs(theta) < 0.05:
                torque *= 0.001
            
            # Add small corrective torque to maintain stability
            if abs(theta) < self.stable_tolerance and abs(theta_dot) < self.velocity_tolerance:
                self.stable_counter += 1
                if self.stable_counter > self.stable_threshold:
                    torque *= 0.00001
                    self.stable_phase = True
            else:
                self.stable_counter = 0
                
        # Apply damping to prevent oscillations
        if abs(theta) > 0.1:
            torque -= self.damping_factor * theta_dot
            
        # Prevent large torque spikes
        if abs(torque) > 1.5 and abs(theta) > 0.15:
            torque = np.clip(torque, -1.5, 1.5)
            
        # Clip torque to valid range
        torque = np.clip(torque, self.min_torque, self.max_torque)
        
        # Add small random exploration
        torque += np.random.normal(0, self.exploration_noise)
        
        # Store previous values
        self.prev_theta = theta
        self.prev_theta_dot = theta_dot
        
        return np.array([torque])