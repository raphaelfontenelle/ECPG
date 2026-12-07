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
        self.target_angular_velocity = 0.0
        self.side_thrust_counter = 0
        self.max_side_thrust = 4
        self.hover_altitude = 0.30
        self.landing_zone_width = 0.10
        self.descent_rate = -0.60
        self.max_horizontal_velocity = 0.30
        self.max_vertical_velocity = 0.50
        self.angle_threshold = 0.03
        self.position_threshold = 0.03
        self.velocity_threshold = 0.08
        self.min_altitude_for_side_thrust = 0.60
        self.stabilization_distance = 0.40
        self.max_lateral_velocity = 0.25
        self.max_angular_velocity = 0.20
        self.min_landing_altitude = 0.12
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.prev_angle = 0.0
        self.prev_vx = 0.0
        self.prev_vy = 0.0
        self.prev_angular_velocity = 0.0
        self.land_count = 0
        self.stabilize_count = 0
        self.prev_action = 0
        self.thrust_history = []
        self.max_thrust_history = 6
        self.gain_p = 1.0
        self.gain_d = 1.0
        self.gain_i = 0.01
        self.integral_error = 0.0
        self.prev_error = 0.0
        self.landing_zone_center = 0.0
        self.max_main_thrust = 1.0
        self.min_main_thrust = 0.0
        self.max_side_thrust = 1.0
        self.min_side_thrust = 0.0
        self.stable_landing_altitude = 0.15
        self.stable_landing_velocity = 0.15
        self.stable_angle = 0.05
        self.stable_angular_velocity = 0.05
        self.terminal_velocity = 0.3
        self.terminal_angle = 0.1
        self.terminal_angular_velocity = 0.1
        self.thrust_reduction_factor = 0.8
        self.thrust_increase_factor = 1.2
        self.thrust_smoothing = 0.3
        self.max_thrust_duration = 3
        self.min_thrust_duration = 1
        self.thrust_duration_counter = 0
        self.thrust_active = False
        self.thrust_direction = 0
        self.last_side_thrust = 0
        self.stabilization_mode = False
        self.landing_mode = False
        self.landing_zone_reached = False
        self.landed = False
        self.prev_landed = False
        self.landing_success = False
        self.fuel_cost = 0.0
        self.crash_penalty = 0.0
        self.landing_bonus = 0.0
        self.shaping_reward = 0.0
        self.reward = 0.0
        self.max_reward = -100.0
        self.min_reward = -1000.0
        self.reward_buffer = []
        self.max_buffer_size = 100
        self.reward_history = []
        self.max_history_size = 1000
        self.episode_count = 0
        self.total_episodes = 0
        self.success_count = 0
        self.max_success_count = 1000
        self.success_rate = 0.0
        self.min_success_rate = 0.05
        self.max_success_rate = 0.95
        self.stable_count = 0
        self.max_stable_count = 100
        self.stable_threshold = 0.01
        self.stable_mode = False
        self.stable_counter = 0
        self.stable_target_x = 0.0
        self.stable_target_y = 0.0
        self.stable_target_vx = 0.0
        self.stable_target_vy = 0.0
        self.stable_target_angle = 0.0
        self.stable_target_angular_velocity = 0.0
        self.stable_position = [0.0, 0.0]
        self.stable_velocity = [0.0, 0.0]
        self.stable_angle = 0.0
        self.stable_angular_velocity = 0.0
        self.stable_leg_contacts = [0, 0]
        self.stable_altitude = 0.0
        self.stable_lateral_velocity = 0.0
        self.stable_vertical_velocity = 0.0
        self.stable_horizontal_position = 0.0
        self.stable_vertical_position = 0.0
        self.stable_landing_zone_width = 0.10
        self.stable_landing_zone_center = 0.0
        self.stable_landing_zone_reached = False
        self.stable_landing_zone_threshold = 0.05
        self.stable_landing_zone_tolerance = 0.02
        self.stable_landing_zone_margin = 0.05
        self.stable_landing_zone_margin_tolerance = 0.01
        self.stable_landing_zone_margin_threshold = 0.02
        self.stable_landing_zone_margin_factor = 1.0
        self.stable_landing_zone_margin_factor_threshold = 0.01
        self.stable_landing_zone_margin_factor_tolerance = 0.001
        self.stable_landing_zone_margin_factor_increment = 0.01
        self.stable_landing_zone_margin_factor_decrement = 0.01
        self.stable_landing_zone_margin_factor_min = 0.0
        self.stable_landing_zone_margin_factor_max = 1.0
        self.stable_landing_zone_margin_factor_default = 0.5
        self.stable_landing_zone_margin_factor_current = 0.5
        self.stable_landing_zone_margin_factor_last = 0.5
        self.stable_landing_zone_margin_factor_change = 0.0
        self.stable_landing_zone_margin_factor_change_threshold = 0.01
        self.stable_landing_zone_margin_factor_change_tolerance = 0.001
        self.stable_landing_zone_margin_factor_change_increment = 0.01
        self.stable_landing_zone_margin_factor_change_decrement = 0.01
        self.stable_landing_zone_margin_factor_change_min = 0.0
        self.stable_landing_zone_margin_factor_change_max = 1.0
        self.stable_landing_zone_margin_factor_change_default = 0.5
        self.stable_landing_zone_margin_factor_change_current = 0.5
        self.stable_landing_zone_margin_factor_change_last = 0.5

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
        
        # Initialize actions
        main_engine = 0
        side_engine = 0
        
        # Determine if we are in landing zone
        in_landing_zone = abs(x) < self.landing_zone_width and y < 0.2
        
        # Stabilize rotation before landing
        if abs(angle) > self.angle_threshold:
            self.stabilize_count += 1
            if self.stabilize_count > 4:
                if abs(angular_velocity) > self.max_angular_velocity:
                    if angle > 0:
                        side_engine = 3  # Fire right engine to reduce rotation
                    else:
                        side_engine = 2  # Fire left engine to reduce rotation
                else:
                    # Stabilize angle
                    if angle > 0:
                        side_engine = 3
                    else:
                        side_engine = 2
        else:
            self.stabilize_count = 0
            
        # Land gently
        if in_landing_zone:
            self.land_count += 1
            if self.land_count > 3:
                # Slow down descent
                if abs(vy) > self.velocity_threshold:
                    main_engine = 1
                elif abs(vy) > self.velocity_threshold * 0.5:
                    main_engine = 1
                else:
                    main_engine = 0
            else:
                main_engine = 1
        else:
            self.land_count = 0
            
        # Control horizontal position
        if abs(x) > self.position_threshold and y < self.min_altitude_for_side_thrust:
            if abs(vx) < self.max_lateral_velocity:
                if x > 0:
                    side_engine = 3
                else:
                    side_engine = 2
            else:
                # Reduce horizontal velocity
                if x > 0:
                    side_engine = 2
                else:
                    side_engine = 3
                    
        # Control angle
        if abs(angle) > self.angle_threshold and abs(angular_velocity) < self.max_angular_velocity:
            if angle > 0:
                side_engine = 2
            else:
                side_engine = 3
                
        # Apply proportional control for angle
        if abs(angle) > self.angle_threshold and abs(angular_velocity) > self.max_angular_velocity:
            if angle > 0:
                side_engine = 2
            else:
                side_engine = 3
                
        # Control side thrust duration to prevent oscillations
        if side_engine != 0:
            self.side_thrust_counter += 1
            if self.side_thrust_counter > self.max_side_thrust:
                side_engine = 0
                self.side_thrust_counter = 0
        else:
            self.side_thrust_counter = 0
            
        # Avoid oscillations by limiting thrust pulses
        if len(self.thrust_history) >= self.max_thrust_history:
            self.thrust_history.pop(0)
        self.thrust_history.append(side_engine)
        
        # If we have too many of the same side thrust, reduce it
        if len(self.thrust_history) >= 3 and self.thrust_history[-1] == self.thrust_history[-2] == self.thrust_history[-3]:
            if side_engine != 0:
                side_engine = 0
                
        # Choose action based on conditions
        if main_engine == 1:
            if side_engine == 2:
                return 3
            elif side_engine == 3:
                return 2
            else:
                return 1
        else:
            if side_engine == 2:
                return 3
            elif side_engine == 3:
                return 2
            else:
                return 0