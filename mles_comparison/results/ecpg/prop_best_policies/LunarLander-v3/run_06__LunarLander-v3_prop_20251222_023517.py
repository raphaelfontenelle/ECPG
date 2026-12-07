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
        self.threshold = 0.05
        self.max_altitude = 1.8
        self.landing_zone_width = 0.3
        self.max_velocity = 0.4
        self.max_angle = 0.15
        self.min_altitude = 0.1
        self.stabilize_threshold = 0.08
        self.thrust_threshold = 0.12
        self.fuel_cost = 0.015
        self.altitude_threshold = 0.25
        self.velocity_threshold = 0.2
        self.angle_threshold = 0.18
        self.position_threshold = 0.12
        self.stabilize_gain = 3.5
        self.landing_gain = 6.0
        self.correction_gain = 5.0
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.prev_angle = 0.0
        self.prev_vx = 0.0
        self.prev_vy = 0.0
        self.landing_phase = False
        self.stabilize_counter = 0
        self.max_stabilize = 40
        self.max_altitude_for_thrust = 1.3
        self.min_velocity_for_thrust = 0.18
        self.max_velocity_for_thrust = 0.35
        self.thrust_reduction_factor = 0.90
        self.thrust_active = False
        self.thrust_start_time = 0
        self.thrust_duration = 0.40
        self.stabilize_angle = 0.09
        self.stabilize_velocity = 0.09
        self.landing_altitude = 0.15
        self.landing_velocity = 0.10
        self.landing_position = 0.09
        self.max_landing_altitude = 0.42
        self.max_landing_velocity = 0.16
        self.max_landing_angle = 0.11
        self.landing_zone_x = 0.0
        self.landing_zone_width = 0.35
        self.min_landing_altitude = 0.18
        self.max_landing_speed = 0.18
        self.max_landing_angle = 0.09
        self.stabilize_zone = 0.26
        self.landing_zone_margin = 0.08
        
    def __call__(self, state):
        # Extract state components
        x = state[0]
        y = state[1]
        vx = state[2]
        vy = state[3]
        angle = state[4]
        angular_velocity = state[5]
        leg0_contact = state[6]
        leg1_contact = state[7]
        
        # If both legs are touching, stop all engines
        if leg0_contact and leg1_contact:
            return 0
            
        # Determine if we should fire main engine
        main_thrust = 0
        
        # Landing phase logic
        if y < self.min_landing_altitude:
            # Final landing phase
            if abs(vy) > self.max_landing_speed:
                main_thrust = 1
            elif abs(vy) > 0.08:
                main_thrust = 1
        elif y < 0.40 and abs(vy) > 0.25:
            # Early deceleration
            main_thrust = 1
        elif abs(vy) > 0.42 and y < 0.85:
            # Emergency deceleration
            main_thrust = 1
        elif y < 0.60 and abs(vy) > 0.17:
            # Gradual deceleration
            thrust_reduction = max(0.0, 1.0 - (y / self.max_altitude_for_thrust))
            if thrust_reduction > 0.55:
                main_thrust = 1
                
        # Determine if we should fire side thrusters
        side_thrust = 0
        
        # Stabilize orientation
        if abs(angle) > self.stabilize_angle:
            # Fire side thrusters to correct angle
            side_thrust = 1 if angle < 0 else 2
        elif abs(angular_velocity) > self.stabilize_velocity:
            # Fire side thrusters to counter angular velocity
            side_thrust = 1 if angular_velocity < 0 else 2
        elif abs(x) > self.landing_position:
            # Fire side thrusters to correct horizontal position
            side_thrust = 1 if x < 0 else 2
            
        # Adjust thrust based on proximity to landing zone
        if abs(x) < self.stabilize_zone:
            # Reduce side thrust when near landing zone
            if abs(angle) < self.max_landing_angle:
                # Reduce side thrust to prevent oscillation
                if side_thrust == 1:
                    side_thrust = 0
                elif side_thrust == 2:
                    side_thrust = 0
                    
        # When near platform, use minimal thrust
        if y < 0.18 and abs(vy) < 0.11:
            main_thrust = 0
            
        # Prevent excessive thrust
        if self.thrust_active and (self.thrust_start_time + self.thrust_duration) > 0:
            # Do not apply thrust if already active
            main_thrust = 0
            
        # Choose action based on thrust decisions
        if main_thrust == 1:
            action = 2  # Fire main engine
        elif side_thrust == 1:
            action = 1  # Fire left side thruster
        elif side_thrust == 2:
            action = 3  # Fire right side thruster
        else:
            action = 0  # No action
            
        return int(action)