import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.target_x = 0.0
        self.target_y = 0.0
        self.target_vx = 0.0
        self.target_vy = -0.12
        self.target_angle = 0.0
        self.thresholds = {
            'vertical_distance': 0.12,
            'horizontal_distance': 0.18,
            'velocity_magnitude': 0.28,
            'angle': 0.08
        }
        self.gains = {
            'vertical': 4.0,
            'horizontal': 3.5,
            'angle': 3.0
        }
        self.prev_angle = 0.0
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.main_engine_active = False
        self.side_thruster_active = False
        self.thrust_timer = 0
        self.stabilize_angle = False
        self.stabilize_position = False
        self.landing_zone_width = 0.30
        self.max_horizontal_velocity = 0.12
        self.max_vertical_velocity = 0.20
        self.safe_landing_velocity = 0.09
        self.safe_landing_angle = 0.06
        self.min_altitude = 0.06
        self.max_altitude = 0.40
        self.soft_landing_altitude = 0.18
        self.angle_threshold = 0.12
        self.velocity_threshold = 0.18
        self.position_threshold = 0.08
        self.max_thrust_duration = 4
        self.thrust_cooldown = 0
        self.stabilization_threshold = 0.05
        self.landing_phase = False
        self.need_to_stabilize = False
        self.need_to_brake = False
        self.land_count = 0
        self.prev_vy = 0.0
        self.prev_vx = 0.0
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.prev_angle = 0.0
        self.stabilization_count = 0
        self.brake_count = 0
        self.stabilize_target = 0.0
        self.stabilize_threshold = 0.04
        self.brake_threshold = 0.12
        self.landing_zone_center = 0.0
        self.landing_zone_width = 0.22
        self.max_landing_velocity = 0.18
        self.max_landing_angle = 0.12
        self.max_altitude_for_brake = 0.22
        self.min_altitude_for_brake = 0.06
        self.max_altitude_for_stabilize = 0.32
        self.min_altitude_for_stabilize = 0.12
        self.stabilize_angle_threshold = 0.06
        self.stabilize_position_threshold = 0.06
        self.max_horizontal_speed = 0.12
        self.max_vertical_speed = 0.20
        self.min_altitude_for_landing = 0.12
        self.max_landing_altitude = 0.28
        self.max_altitude_for_main_engine = 0.42
        self.min_altitude_for_main_engine = 0.06
        self.max_altitude_for_side_thrust = 0.32
        self.min_altitude_for_side_thrust = 0.06
        self.stabilize_countdown = 0
        self.brake_countdown = 0
        self.landing_countdown = 0
        self.prev_leg1 = False
        self.prev_leg2 = False
        self.leg_contact_count = 0
        self.landing_detected = False
        self.emergency_brake = False
        self.emergency_brake_count = 0
        self.emergency_brake_threshold = 0.55
        self.emergency_brake_angle = 0.22
        self.emergency_brake_velocity = 0.45
        self.emergency_brake_altitude = 0.12
        self.stabilize_angle_gain = 1.2
        self.stabilize_position_gain = 1.2
        self.brake_gain = 1.2
        self.landing_gain = 1.2
        self.max_stabilize_count = 6
        self.max_brake_count = 6
        self.max_landing_count = 6
        self.stabilize_angle_active = False
        self.stabilize_position_active = False
        self.brake_active = False
        self.landing_active = False
        self.stabilize_count = 0
        self.brake_count = 0
        self.landing_count = 0
        self.stabilize_angle_count = 0
        self.stabilize_position_count = 0
        self.brake_count_count = 0
        self.landing_count_count = 0
        self.stabilize_angle_timer = 0
        self.stabilize_position_timer = 0
        self.brake_timer = 0
        self.landing_timer = 0
        self.stabilize_angle_duration = 4
        self.stabilize_position_duration = 4
        self.brake_duration = 4
        self.landing_duration = 4
        self.stabilize_angle_timer_count = 0
        self.stabilize_position_timer_count = 0
        self.brake_timer_count = 0
        self.landing_timer_count = 0
        self.stabilize_angle_timer_max = 4
        self.stabilize_position_timer_max = 4
        self.brake_timer_max = 4
        self.landing_timer_max = 4
        self.stabilize_angle_state = 0
        self.stabilize_position_state = 0
        self.brake_state = 0
        self.landing_state = 0
        self.stabilize_angle_action = 0
        self.stabilize_position_action = 0
        self.brake_action = 0
        self.landing_action = 0
        self.stabilize_angle_action_count = 0
        self.stabilize_position_action_count = 0
        self.brake_action_count = 0
        self.landing_action_count = 0
        self.stabilize_angle_action_max = 1
        self.stabilize_position_action_max = 1
        self.brake_action_max = 1
        self.landing_action_max = 1
        self.stabilize_angle_action_min = 0
        self.stabilize_position_action_min = 0
        self.brake_action_min = 0
        self.landing_action_min = 0
        self.stabilize_angle_action_step = 1
        self.stabilize_position_action_step = 1
        self.brake_action_step = 1
        self.landing_action_step = 1
        self.stabilize_angle_action_range = 1
        self.stabilize_position_action_range = 1
        self.brake_action_range = 1
        self.landing_action_range = 1
        self.stabilize_angle_action_offset = 0
        self.stabilize_position_action_offset = 0
        self.brake_action_offset = 0
        self.landing_action_offset = 0
        self.stabilize_angle_action_gain = 1.2
        self.stabilize_position_action_gain = 1.2
        self.brake_action_gain = 1.2
        self.landing_action_gain = 1.2
        self.stabilize_angle_action_threshold = 0.01
        self.stabilize_position_action_threshold = 0.01
        self.brake_action_threshold = 0.01
        self.landing_action_threshold = 0.01
        self.stabilize_angle_action_max_count = 12
        self.stabilize_position_action_max_count = 12
        self.brake_action_max_count = 12
        self.landing_action_max_count = 12
        self.stabilize_angle_action_min_count = 0
        self.stabilize_position_action_min_count = 0
        self.brake_action_min_count = 0
        self.landing_action_min_count = 0
        self.stabilize_angle_action_step_count = 1
        self.stabilize_position_action_step_count = 1
        self.brake_action_step_count = 1
        self.landing_action_step_count = 1
        self.stabilize_angle_action_range_count = 1
        self.stabilize_position_action_range_count = 1
        self.brake_action_range_count = 1
        self.landing_action_range_count = 1
        self.stabilize_angle_action_offset_count = 0
        self.stabilize_position_action_offset_count = 0
        self.brake_action_offset_count = 0
        self.landing_action_offset_count = 0
        self.stabilize_angle_action_gain_count = 1.2
        self.stabilize_position_action_gain_count = 1.2
        self.brake_action_gain_count = 1.2
        self.landing_action_gain_count = 1.2
        self.stabilize_angle_action_threshold_count = 0.01
        self.stabilize_position_action_threshold_count = 0.01
        self.brake_action_threshold_count = 0.01
        self.landing_action_threshold_count = 0.01
        
    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact = state
        
        # Early termination if legs are touching
        if leg1_contact or leg2_contact:
            self.land_count += 1
            if self.land_count > 5:
                return 0
            else:
                return 2  # Fire main engine to stop descent
        
        main_engine = 0
        side_thrust = 0
        
        # Determine if we should fire main engine
        # Soft landing phase - fire main engine when close to ground and descending
        if y < self.soft_landing_altitude and abs(vy) > self.velocity_threshold:
            main_engine = 1
        # Normal descent phase - fire main engine when descending and close to ground
        elif y < self.max_altitude and abs(vy) > self.max_vertical_velocity and abs(angle) < self.safe_landing_angle:
            main_engine = 1
        # Emergency braking
        elif abs(vy) > self.emergency_brake_threshold:
            main_engine = 1
            
        # Stabilize angle first if needed
        if abs(angle) > self.stabilization_threshold:
            self.stabilize_angle_active = True
            self.stabilize_angle_count += 1
            if angle > 0:
                side_thrust = 3  # Fire right thruster to reduce angle
            else:
                side_thrust = 1  # Fire left thruster to reduce angle
        # Adjust horizontal position
        elif abs(x) > self.position_threshold and self.stabilize_angle_active == False:
            self.stabilize_position_active = True
            self.stabilize_position_count += 1
            # Only fire thrusters when moving away from target
            if x < -0.03:
                side_thrust = 1  # Fire left thruster
            elif x > 0.03:
                side_thrust = 3  # Fire right thruster
            else:
                side_thrust = 0  # No side thrust needed
        else:
            # Slow down horizontal movement if needed
            if abs(vx) > self.max_horizontal_velocity:
                self.brake_active = True
                self.brake_count += 1
                if vx > 0:
                    side_thrust = 1  # Fire left thruster to slow down
                else:
                    side_thrust = 3  # Fire right thruster to slow down
        
        # Implement thrust cooldown to prevent oscillation
        if self.thrust_cooldown > 0:
            self.thrust_cooldown -= 1
            if side_thrust != 0:
                side_thrust = 0
        else:
            self.thrust_cooldown = 3
            
        # Choose action based on conditions
        action = 0
        if main_engine == 1 and side_thrust == 0:
            action = 2  # Fire main engine only
        elif main_engine == 1 and side_thrust == 1:
            action = 2  # Fire main engine and left thruster
        elif main_engine == 1 and side_thrust == 3:
            action = 3  # Fire main engine and right thruster
        elif main_engine == 0 and side_thrust == 1:
            action = 1  # Fire left thruster only
        elif main_engine == 0 and side_thrust == 3:
            action = 3  # Fire right thruster only
        else:
            action = 0  # No action
        
        # Ensure action is within valid range
        action = max(0, min(3, action))
        
        return int(action)