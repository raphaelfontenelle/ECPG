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
        self.threshold = 0.15
        self.main_thrust_threshold = 0.35
        self.side_thrust_threshold = 0.20
        self.landing_zone = (-0.25, 0.25)
        self.max_angle = 0.20
        self.prev_action = 0
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.prev_vx = 0.0
        self.prev_vy = 0.0
        self.prev_angle = 0.0
        self.land_zone_width = 0.5
        self.max_altitude = 0.75
        self.min_altitude = 0.10
        self.max_velocity = 0.20
        self.angle_threshold = 0.20
        self.landing_velocity_threshold = 0.08
        self.landing_position_threshold = 0.06
        self.stabilize_altitude = 0.35
        self.stabilize_velocity = 0.12
        self.hover_altitude = 0.20
        self.hover_velocity = 0.06
        self.correction_threshold = 0.05
        self.landing_zone_width = 0.5
        self.max_main_thrust = 0.85
        self.min_main_thrust = 0.25
        self.side_thrust_magnitude = 0.45
        self.main_thrust_magnitude = 0.75
        self.angle_correction_factor = 0.45
        self.position_correction_factor = 0.30
        self.velocity_correction_factor = 0.35
        self.max_angle_correction = 0.25
        self.min_altitude_correction = 0.12
        self.max_velocity_correction = 0.20
        self.landing_speed = 0.12
        self.landing_position = 0.05
        self.landing_angle = 0.08
        self.safe_distance = 0.20
        self.landing_zone_tolerance = 0.08
        self.stable_approach = 0.12
        self.stable_velocity = 0.09
        self.stable_angle = 0.09
        self.final_correction = 0.05
        self.final_velocity = 0.06
        self.final_angle = 0.05
        self.early_correction = 0.10
        self.early_velocity = 0.20
        self.early_angle = 0.12
        self.early_position = 0.12
        self.early_altitude = 0.35
        self.early_main_thrust = 0.65
        self.early_side_thrust = 0.55
        self.landing_correction = 0.05
        self.landing_velocity_threshold = 0.08
        self.landing_position_threshold = 0.06
        self.landing_angle_threshold = 0.08
        self.landing_altitude = 0.12
        self.landing_main_thrust = 0.45
        self.landing_side_thrust = 0.35
        self.landing_stabilization = 0.05
        self.landing_stabilization_velocity = 0.06
        self.landing_stabilization_angle = 0.06
        self.landing_stabilization_position = 0.05
        self.landing_stabilization_altitude = 0.08
        self.landing_stabilization_main_thrust = 0.25
        self.landing_stabilization_side_thrust = 0.20
        self.landing_stabilization_correction = 0.02
        self.landing_stabilization_correction_velocity = 0.05
        self.landing_stabilization_correction_angle = 0.05
        self.landing_stabilization_correction_position = 0.02
        self.landing_stabilization_correction_altitude = 0.05
        self.landing_stabilization_correction_main_thrust = 0.05
        self.landing_stabilization_correction_side_thrust = 0.05
        self.landing_zone_width = 0.5
        self.landing_position_tolerance = 0.04
        self.landing_angle_tolerance = 0.08
        self.landing_velocity_tolerance = 0.08
        self.landing_altitude_tolerance = 0.04
        self.stabilization_altitude = 0.25
        self.stabilization_velocity = 0.08
        self.stabilization_angle = 0.06
        self.stabilization_position = 0.04
        self.stabilization_main_thrust = 0.35
        self.stabilization_side_thrust = 0.25
        self.stabilization_correction = 0.04
        self.stabilization_correction_velocity = 0.04
        self.stabilization_correction_angle = 0.04
        self.stabilization_correction_position = 0.04
        self.stabilization_correction_altitude = 0.04
        self.stabilization_correction_main_thrust = 0.04
        self.stabilization_correction_side_thrust = 0.04
        self.landing_phase_altitude = 0.08
        self.landing_phase_velocity = 0.06
        self.landing_phase_angle = 0.04
        self.landing_phase_position = 0.02
        self.landing_phase_main_thrust = 0.25
        self.landing_phase_side_thrust = 0.15
        self.landing_phase_correction = 0.01
        self.landing_phase_correction_velocity = 0.01
        self.landing_phase_correction_angle = 0.01
        self.landing_phase_correction_position = 0.01
        self.landing_phase_correction_altitude = 0.01
        self.landing_phase_correction_main_thrust = 0.01
        self.landing_phase_correction_side_thrust = 0.01
        
    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg0_contact, leg1_contact = state
        
        # Initialize action
        action = 0
        
        # Determine if we're in the landing phase
        landing_phase = y < self.landing_phase_altitude
        
        # Stabilize angle early
        if abs(angle) > self.stabilization_angle:
            if angle > 0:
                action = 3  # Fire right thruster
            else:
                action = 2  # Fire left thruster
        # Early lateral correction
        elif y < self.early_altitude and abs(x) > self.early_position:
            if x > 0:
                action = 3  # Fire right thruster
            else:
                action = 2  # Fire left thruster
        # Main descent control
        elif y > self.max_altitude and abs(vy) > self.main_thrust_threshold:
            action = 1  # Fire main engine
        # Reduce main thrust when near ground
        elif y < self.stabilize_altitude and abs(vy) > self.stabilize_velocity:
            action = 1  # Fire main engine
        # Fine-tune position and velocity
        elif abs(vy) > self.landing_velocity_threshold and y < self.stabilize_altitude:
            action = 1  # Fire main engine to slow descent
        # Final adjustments
        elif abs(x) > 0.03 and abs(vx) < 0.15:
            if x > 0:
                action = 3  # Fire right thruster
            else:
                action = 2  # Fire left thruster
        # Prevent oscillation
        elif abs(x) < 0.015 and abs(vx) < 0.015:
            action = 0  # No thrust
        # Land gently
        elif landing_phase and abs(vy) < self.landing_velocity_threshold:
            if abs(x) < self.landing_position_threshold and abs(vx) < self.landing_velocity_threshold:
                action = 0  # No thrust
            elif abs(x) > 0.03:
                if x > 0:
                    action = 3  # Fire right thruster
                else:
                    action = 2  # Fire left thruster
            else:
                action = 0  # No thrust
        # Soft landing phase
        elif landing_phase and abs(vy) > self.landing_velocity_threshold:
            action = 1  # Fire main engine to slow descent
        # Final stabilization
        elif abs(x) < 0.02 and abs(vx) < 0.02 and abs(angle) < 0.05:
            action = 0  # No thrust
            
        # Ensure action is valid
        action = max(0, min(3, int(action)))
        
        return int(action)