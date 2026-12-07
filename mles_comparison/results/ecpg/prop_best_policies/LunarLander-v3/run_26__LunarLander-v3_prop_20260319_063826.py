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
        self.target_angular_velocity = 0.0
        self.initial_height = None
        self.kp_altitude = 3.5
        self.kp_velocity = 2.0
        self.kp_angle = 4.0
        self.kp_angular_velocity = 2.5
        self.prev_vy = 0.0
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.landing_zone_buffer = 0.12
        self.max_horizontal_velocity = 0.22
        self.max_vertical_velocity = 0.30
        self.thrust_threshold = 0.28
        self.landing_pad_width = 0.25
        self.max_thrust = 1.0
        self.min_thrust = 0.0
        self.stabilization_threshold = 0.38
        self.landing_velocity_threshold = 0.10
        self.max_angle = 0.12
        self.max_angular_velocity = 0.18
        self.landing_stage = 0
        self.landed = False
        self.prev_altitude_ratio = 1.0
        
    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg0_contact, leg1_contact = state
        
        if self.initial_height is None:
            self.initial_height = y
            
        main_thrust = 0
        
        altitude_error = self.target_y - y
        velocity_error = self.target_vy - vy
        
        altitude_ratio = y / self.initial_height
        
        # Stabilize vertical velocity early with smoother control
        if abs(vy) > 0.32:
            main_thrust = 1
        elif abs(vy) > 0.22 and altitude_ratio < 0.42:
            main_thrust = 1
        elif abs(vy) > 0.14 and altitude_ratio < 0.32:
            main_thrust = 1
        elif abs(vy) > 0.09 and altitude_ratio < 0.22:
            main_thrust = 1
        else:
            if abs(angle) > 0.07:
                main_thrust = 1
                
        # Reduce thrust when close to landing zone
        if altitude_ratio < 0.22 and abs(vy) > 0.22:
            thrust_reduction_factor = max(0.42, 1.0 - (abs(vy) - 0.22) * 0.22)
            main_thrust = int(main_thrust * thrust_reduction_factor)
            
        # Fine-tune for landing
        if altitude_ratio < 0.09:
            if abs(vy) > 0.20:
                main_thrust = 1
            elif abs(vy) > 0.12:
                main_thrust = 1
            else:
                main_thrust = 0
                
        side_thrust = 0
        
        x_error = self.target_x - x
        x_velocity_error = self.target_vx - vx
        
        # Lateral control with more precise adjustments
        if abs(x_error) > self.landing_zone_buffer:
            if abs(vx) > self.max_horizontal_velocity:
                if vx > 0:
                    side_thrust = 1
                else:
                    side_thrust = 2
            else:
                if x_error > 0:
                    side_thrust = 1
                else:
                    side_thrust = 2
                    
        # Angular control with proportional response
        if abs(angular_velocity) > 0.012:
            if angular_velocity > 0:
                side_thrust = 2
            else:
                side_thrust = 1
                
        # Prevent oscillation
        if abs(vy) > 0.22 and side_thrust != 0:
            side_thrust = 0
            
        # Prioritize vertical stabilization over lateral
        if abs(vy) > 0.17 and abs(x_error) > self.landing_zone_buffer:
            side_thrust = 0
            
        # Ensure proper landing orientation
        if abs(angle) > 0.10:
            if angle > 0:
                side_thrust = 2
            else:
                side_thrust = 1
                
        # Adjust thrust timing
        if altitude_ratio < 0.09 and abs(vy) < 0.12:
            main_thrust = 0
            
        # Prevent crash
        if abs(vy) > self.max_vertical_velocity and main_thrust == 1:
            main_thrust = 0
            
        # Prevent oscillation by reducing side thrust when vertical velocity is high
        if abs(vy) > 0.27 and abs(x_error) > self.landing_zone_buffer:
            side_thrust = 0
            
        # Use PID-like control for smoother approach
        if altitude_ratio < 0.14 and abs(vy) < 0.12:
            main_thrust = 0
            
        # Final landing phase - reduce thrust to prevent bouncing
        if altitude_ratio < 0.06 and abs(vy) < 0.07:
            main_thrust = 0
            
        # Fine-tune angle control for landing
        if abs(angle) > 0.12:
            if angle > 0:
                side_thrust = 2
            else:
                side_thrust = 1
                
        # Early stabilization to avoid oscillation
        if abs(vy) > 0.22 and altitude_ratio < 0.42:
            main_thrust = 1
            
        # Ensure consistent thrust reduction during final approach
        if altitude_ratio < 0.07 and abs(vy) < 0.12:
            main_thrust = 0
            
        # Avoid overcorrecting with side thrusters
        if abs(vx) < 0.06 and abs(x_error) < 0.06:
            side_thrust = 0
            
        # Final adjustment for landing
        if abs(vy) < 0.07 and abs(angle) < 0.07 and altitude_ratio < 0.06:
            main_thrust = 0
            
        # Use main engine only when needed
        if main_thrust == 1 and side_thrust == 0:
            action = 2
        elif side_thrust == 1:
            action = 1
        elif side_thrust == 2:
            action = 3
        else:
            action = 0
            
        return int(action)