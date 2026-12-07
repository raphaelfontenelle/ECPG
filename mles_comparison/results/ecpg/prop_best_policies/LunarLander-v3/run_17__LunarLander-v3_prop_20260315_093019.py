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
        self.angle_threshold = 0.03
        self.vertical_velocity_threshold = -0.15
        self.horizontal_velocity_threshold = 0.01
        self.position_threshold = 0.03
        self.fuel_cost_main = 0.3
        self.fuel_cost_side = 0.03
        self.landing_velocity_threshold = 0.04
        self.landing_position_threshold = 0.01
        self.max_angle = 0.08
        self.max_velocity = 0.25
        self.min_altitude = 0.1
        self.max_altitude = 0.6
        self.safe_distance = 0.25
        self.stable_landing = False
        self.landing_pad_width = 0.2
        self.landing_zone_x = 0.0
        self.landing_zone_y = 0.0
        self.descent_threshold = 0.25
        self.main_engine_delay = 0.15
        self.thruster_activation_threshold = 0.2
        self.landing_throttle = 0.3
        self.landing_altitude_threshold = 0.01
        self.landing_velocity_limit = 0.04
        self.landing_horizontal_velocity_limit = 0.007
        self.landing_angle_limit = 0.015
        self.prev_angle = 0.0
        self.prev_vy = 0.0
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.prev_vx = 0.0
        self.prev_leg_left = 0
        self.prev_leg_right = 0
        self.landing_count = 0
        self.landing_phase = False
        self.side_thruster_cooldown = 0
        self.main_engine_cooldown = 0

    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg_left, leg_right = state
        
        # Track previous state
        self.prev_x = x
        self.prev_y = y
        self.prev_vx = vx
        self.prev_vy = vy
        self.prev_angle = angle
        self.prev_leg_left = leg_left
        self.prev_leg_right = leg_right
        
        # Cooldown for thrusters to prevent oscillation
        if self.side_thruster_cooldown > 0:
            self.side_thruster_cooldown -= 1
        if self.main_engine_cooldown > 0:
            self.main_engine_cooldown -= 1
            
        # Early descent stabilization
        if y > self.max_altitude - self.main_engine_delay:
            # Reduce vertical speed early
            if vy < -0.4:
                return 2  # Fire main engine to slow down
            elif abs(angle) > self.angle_threshold:
                # Stabilize angle early
                if angle > 0:
                    return 3  # Fire right engine to reduce angle
                else:
                    return 1  # Fire left engine to reduce angle
            return 0  # Do nothing initially
        
        # Approach phase
        if y < self.max_altitude and y > self.min_altitude:
            # Adjust angle to align with target
            if abs(angle) > self.angle_threshold:
                if angle > 0:
                    return 3  # Fire right engine to reduce angle
                else:
                    return 1  # Fire left engine to reduce angle
            
            # Horizontal correction with damping
            if abs(x) > self.position_threshold and self.side_thruster_cooldown == 0:
                if x > 0:
                    self.side_thruster_cooldown = 4
                    return 3  # Fire right engine
                else:
                    self.side_thruster_cooldown = 4
                    return 1  # Fire left engine
            
            # Vertical velocity control
            if vy < self.target_vy - 0.07:
                return 2  # Fire main engine to slow down
            elif vy > self.target_vy + 0.07:
                return 0  # Stop main engine to prevent overshoot
            
            return 0  # No action needed
        
        # Final approach and landing
        if y <= self.min_altitude:
            self.landing_phase = True
            
            # Ensure upright position
            if abs(angle) > self.landing_angle_limit:
                if angle > 0:
                    return 3  # Fire right engine to reduce angle
                else:
                    return 1  # Fire left engine to reduce angle
            
            # Horizontal position correction
            if abs(x) > self.landing_position_threshold and self.side_thruster_cooldown == 0:
                if x > 0:
                    self.side_thruster_cooldown = 4
                    return 3  # Fire right engine
                else:
                    self.side_thruster_cooldown = 4
                    return 1  # Fire left engine
            
            # Vertical velocity control for landing
            if abs(vy) > self.landing_velocity_threshold:
                if vy < 0:
                    return 2  # Fire main engine to slow down
                else:
                    return 0  # Stop main engine to prevent overshoot
            
            # Final landing
            if leg_left == 1 and leg_right == 1:
                return 0  # No action needed
            
            # If we're close to landing pad and have good velocity, land gently
            if abs(x) < 0.1 and abs(y) < 0.1 and abs(vy) < self.landing_velocity_limit and abs(vx) < self.landing_horizontal_velocity_limit:
                return 0  # No action needed
            else:
                # Apply landing throttle to reduce main engine power
                if abs(y) < self.landing_altitude_threshold:
                    return 2  # Fire main engine to slow down
                else:
                    return 2  # Fire main engine to slow down
            
        return 0  # Default action