import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.target_x = 0.0
        self.target_y = 0.0
        self.target_vx = 0.0
        self.target_vy = -0.15
        self.target_angle = 0.0
        self.thresholds = {
            'distance': 0.25,
            'velocity': 0.25,
            'angle': 0.025
        }
        self.gain = 2.5
        self.max_angle = 0.18
        self.max_vy = -0.75
        self.max_vx = 0.18
        self.land_pad_width = 0.35
        self.land_pad_height = 0.2
        self.land_pad_x = 0.0
        self.land_pad_y = 0.0
        self.land_pad_tolerance = 0.25
        self.stable_landing_threshold = 0.025
        self.landing_zone_width = 0.75
        self.landing_zone_height = 0.55
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.prev_vx = 0.0
        self.prev_vy = 0.0
        self.prev_angle = 0.0
        self.prev_angular_velocity = 0.0
        self.thrust_counter = 0
        self.max_thrust_duration = 10
        self.landing_zone_center = 0.0
        self.landing_zone_width = 0.75
        self.min_landing_speed = 0.12
        self.max_landing_speed = 0.28
        self.max_landing_angle = 0.09
        self.stable_landing = False
        
    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact = state
        
        # Initialize actions
        main_thrust = 0
        side_thrust = 0
        
        # Determine if we are in landing zone
        in_landing_zone = abs(x) < self.landing_zone_width and abs(y) < self.landing_zone_height
        
        # Control vertical velocity
        if y < 0.25 and abs(vy) < self.min_landing_speed:
            main_thrust = 0
        elif y < 0.5 and abs(vy) > self.max_landing_speed:
            main_thrust = 1
        elif y < 0.3 and abs(vy) < self.max_landing_speed and abs(vy) > self.min_landing_speed:
            main_thrust = 1
        elif y < 0.1 and abs(vy) < self.min_landing_speed:
            main_thrust = 0
        elif vy < self.max_vy:
            main_thrust = 1
        elif abs(vy) < self.min_landing_speed and abs(y) < 0.1:
            main_thrust = 0
        elif abs(y) < 0.15 and abs(vy) < 0.15:
            main_thrust = 0
        else:
            main_thrust = 0
            
        # Control horizontal position
        if abs(x) < 0.05 and abs(vx) < 0.05 and abs(y) < 0.1:
            side_thrust = 0
        elif abs(x) > 0.3 and abs(vx) > 0.1:
            if x < 0:
                side_thrust = 2
            else:
                side_thrust = 1
        elif abs(x) > 0.15 and abs(vx) > 0.05:
            if x < 0:
                side_thrust = 2
            else:
                side_thrust = 1
        elif abs(x) < 0.1 and abs(vx) < 0.1 and abs(y) < 0.25:
            side_thrust = 0
        elif abs(x) < 0.2:
            side_thrust = 0
        else:
            if abs(x) > 0.1:
                if x < 0:
                    side_thrust = 2
                else:
                    side_thrust = 1
            else:
                side_thrust = 0
                
        # Adjust for pitch stability
        if abs(angle) > self.max_landing_angle:
            if angle > 0:
                side_thrust = 2
            else:
                side_thrust = 1
        elif abs(angular_velocity) > 0.12:
            if angular_velocity > 0:
                side_thrust = 2
            else:
                side_thrust = 1
                
        # Ensure stable landing
        if abs(y) < 0.15 and abs(vy) < 0.15 and abs(vx) < 0.15:
            main_thrust = 0
            side_thrust = 0
            
        # Limit continuous thrust duration
        if main_thrust == 1:
            self.thrust_counter += 1
            if self.thrust_counter > self.max_thrust_duration:
                main_thrust = 0
                self.thrust_counter = 0
        else:
            self.thrust_counter = 0
            
        # Apply gain to control response
        if main_thrust == 1:
            action = 2
        elif side_thrust == 1:
            action = 1
        elif side_thrust == 2:
            action = 3
        else:
            action = 0
            
        # Store current state for next frame
        self.prev_x = x
        self.prev_y = y
        self.prev_vx = vx
        self.prev_vy = vy
        self.prev_angle = angle
        self.prev_angular_velocity = angular_velocity
        
        return int(action)