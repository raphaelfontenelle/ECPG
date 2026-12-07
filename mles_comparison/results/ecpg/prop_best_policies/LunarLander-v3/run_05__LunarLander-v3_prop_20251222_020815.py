import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp = 2.5
        self.kd = 1.0
        self.angle_threshold = 0.15
        self.velocity_threshold = 0.40
        self.position_threshold = 0.15
        self.landing_zone_width = 0.20
        self.main_engine_threshold = 0.45
        self.side_engine_threshold = 0.27
        self.crash_velocity_limit = 0.80
        self.stabilization_gain = 1.5
        self.landing_gain = 2.0
        self.adaptive_factor = 0.95
        self.random_action_prob = 0.03
        self.max_action = 1.0
        self.min_action = -1.0
        self.target_landing_velocity = -0.14
        self.target_angle = 0.0
        self.max_main_thrust = 0.85
        self.max_side_thrust = 0.55
        self.landing_zone_x = 0.0
        self.landing_zone_y = 0.050
        self.max_descent_speed = 0.52
        self.max_horizontal_speed = 0.35
        self.stable_landing_velocity = -0.160
        self.stable_landing_angle = 0.04
        self.early_landing_threshold = 0.35
        self.stabilize_angle_threshold = 0.30
        self.min_safe_distance = 0.220
        self.max_descent_speed = 0.50
        self.max_horizontal_speed = 0.32
        self.landing_zone_width = 0.21
        self.target_landing_velocity = -0.14
        self.target_angle = 0.0
        self.max_main_thrust = 0.82
        self.max_side_thrust = 0.52
        self.min_safe_distance = 0.225
        self.early_landing_threshold = 0.36
        self.stable_landing_angle = 0.045
        self.stable_landing_velocity = -0.160
        self.crash_velocity_limit = 0.80
        self.random_action_prob = 0.025
        self.side_engine_threshold = 0.24
        self.main_engine_threshold = 0.41
        self.angle_threshold = 0.17
        self.position_threshold = 0.16
        self.landing_zone_y = 0.051

    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg_left, leg_right = state
        
        # Normalize angle to [-pi, pi]
        angle = np.arctan2(np.sin(angle), np.cos(angle))
        
        # Initialize action
        action = 0
        
        # Stabilize angle early
        if abs(angle) > self.stabilize_angle_threshold:
            if angle > 0:
                action = 3  # fire right engine to reduce angle
            else:
                action = 1  # fire left engine to reduce angle
        # Control vertical descent speed
        elif vy < -self.max_descent_speed:
            action = 2  # fire main engine to slow descent
        # Control horizontal drift
        elif abs(vx) > self.max_horizontal_speed:
            if vx > 0:
                action = 1  # fire left engine to slow right drift
            else:
                action = 3  # fire right engine to slow left drift
        # Approach landing zone
        elif y < self.early_landing_threshold:
            if abs(x) > self.landing_zone_width:
                if x > 0:
                    action = 1  # fire left engine to move left
                else:
                    action = 3  # fire right engine to move right
            elif abs(vy) > self.main_engine_threshold:
                action = 2  # fire main engine for soft landing
        # Fine-tune approach to landing zone
        elif y < 0.5 and abs(x) < self.landing_zone_width:
            if abs(vy) > self.main_engine_threshold:
                action = 2  # fire main engine for soft landing
        # Final approach
        elif y < 0.3:
            if abs(vy) > self.main_engine_threshold:
                action = 2  # fire main engine for soft landing
            elif abs(angle) > self.stable_landing_angle:
                if angle > 0:
                    action = 3  # fire right engine to reduce angle
                else:
                    action = 1  # fire left engine to reduce angle
        
        # Prevent crashes
        if y < 0.1 and abs(vy) > self.crash_velocity_limit:
            action = 2  # fire main engine to slow down before crash
            
        # Add some randomness to avoid local minima
        if np.random.random() < self.random_action_prob:
            action = np.random.randint(0, 4)
            
        return action