import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.target_x = 0.0
        self.target_y = 0.0
        self.target_vx = 0.0
        self.target_vy = 0.0
        self.target_angle = 0.0
        self.thrust_threshold = 0.7
        self.angle_threshold = 0.1
        self.landing_zone_width = 0.25
        self.max_altitude = 1.6
        self.min_altitude = 0.06
        self.max_horizontal_velocity = 0.22
        self.max_vertical_velocity = 0.5
        self.stable_landing_velocity = 0.1
        self.stable_angle = 0.05
        self.stable_position = 0.01
        self.landing_velocity_threshold = 0.13
        self.landing_angle_threshold = 0.07
        self.max_landing_altitude = 0.14
        self.min_landing_altitude = 0.025
        self.controlled_descent_threshold = 0.18
        self.stable_landing_zone = 0.025
        self.max_angle = 0.3
        self.min_thrust_altitude = 0.3
        self.max_thrust_altitude = 0.8
        self.smooth_landing_altitude = 0.15
        self.angle_correction_threshold = 0.15
        self.velocity_correction_threshold = 0.1
        self.smooth_landing_gain = 0.9
        self.angle_stabilization_gain = 1.3
        self.position_stabilization_gain = 1.6
        self.landing_velocity_gain = 1.0
        self.landing_altitude_gain = 1.2
        self.thrust_reduction_factor = 0.6
        self.landed = False
        self.landing_velocity = 0.1
        self.landing_angle = 0.07
        self.landing_altitude = 0.025
        self.min_landing_velocity = 0.05
        self.max_landing_velocity = 0.15
        self.max_landing_altitude = 0.15
        self.min_landing_altitude = 0.025
        self.max_landing_angle = 0.1
        self.min_landing_angle = 0.01
        self.max_landing_position = 0.05
        self.min_landing_position = 0.005
        self.max_landing_altitude = 0.15
        self.min_landing_altitude = 0.025
        self.max_landing_velocity = 0.15
        self.min_landing_velocity = 0.05
        self.max_landing_angle = 0.1
        self.min_landing_angle = 0.01
        self.max_landing_position = 0.05
        self.min_landing_position = 0.005
        
    def __call__(self, state):
        # Extract state components
        x, y, vx, vy, angle, angular_velocity, leg0_contact, leg1_contact = state
        
        # If legs are touching, stop all thrust
        if leg0_contact or leg1_contact:
            if abs(vy) < self.stable_landing_velocity and abs(vx) < self.stable_landing_velocity and abs(angle) < self.stable_angle:
                return 0
        
        # Determine if we should fire main engine
        main_thrust = 0
        
        # Determine if we should fire side thrusters
        side_thrust = 0
        
        # Main engine control: controlled descent with gradual deceleration
        if y > self.max_landing_altitude:
            # Early descent phase - use main engine to reduce altitude
            if abs(vy) > self.max_vertical_velocity:
                main_thrust = 1
        elif y <= self.max_landing_altitude and y > self.min_landing_altitude:
            # Mid-descent phase - controlled deceleration
            if abs(vy) > self.landing_velocity_threshold:
                main_thrust = 1
        elif y <= self.min_landing_altitude:
            # Final landing phase - precise control
            if abs(vy) > self.stable_landing_velocity:
                main_thrust = 1
            elif abs(vy) < self.stable_landing_velocity:
                # Reduce thrust to avoid bouncing
                main_thrust = 0
                
        # Side thruster control: stabilize position and angle
        if abs(angle) > self.angle_correction_threshold:
            # Angle stabilization
            if angle > 0:
                side_thrust = 3  # Fire right thruster
            else:
                side_thrust = 2  # Fire left thruster
        elif abs(x) > self.stable_position:
            # Horizontal stabilization
            if x > 0:
                side_thrust = 2  # Fire left thruster
            else:
                side_thrust = 3  # Fire right thruster
                
        # Fine-tune control near landing
        if y < self.controlled_descent_threshold and abs(vy) < self.landing_velocity_threshold:
            # Gradually reduce thrust for smooth landing
            if main_thrust == 1:
                main_thrust = 1
                
        # If we are close to target and stable, stop all thrust
        if abs(x) < self.stable_landing_zone and abs(y) < self.min_landing_altitude and abs(vy) < self.stable_landing_velocity and abs(vx) < self.stable_landing_velocity and abs(angle) < self.landing_angle_threshold:
            return 0
            
        # Determine final action
        if main_thrust == 1:
            return 2  # Fire main engine
        elif side_thrust == 2:
            return 1  # Fire left thruster
        elif side_thrust == 3:
            return 3  # Fire right thruster
        else:
            return 0  # Do nothing
            
        return int(action)