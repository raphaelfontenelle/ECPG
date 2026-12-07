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
        self.main_thrust_gain = 2.0
        self.side_thrust_gain = 3.0
        self.prev_angle = 0.0
        self.prev_angular_velocity = 0.0
        self.landed = False
        self.landing_buffer = 0.12
        self.max_angle = 0.20
        self.max_vertical_velocity = 0.30
        self.max_horizontal_velocity = 0.18
        self.min_altitude = 0.12
        self.max_altitude = 0.80
        self.stabilize_threshold = 0.12
        self.land_threshold = 0.06
        self.land_speed_threshold = 0.12
        self.stable_landing_zone = 0.06
        self.pre_land_altitude = 1.1
        self.pre_land_thrust = 0.6
        self.land_zone_width = 0.18
        self.max_landing_speed = 0.09
        self.max_landing_angle = 0.09
        self.stabilization_gain = 0.7
        self.thrust_reduction_factor = 0.7
        self.safe_landing_altitude = 0.22
        self.safe_landing_speed = 0.14
        self.min_safe_altitude = 0.27
        self.max_safe_altitude = 0.58
        
        # PID controller for vertical velocity
        self.integral_vy = 0.0
        self.prev_vy = 0.0
        self.kp_vy = 1.2
        self.ki_vy = 0.12
        self.kd_vy = 0.38
        self.max_integral_vy = 1.5
        
        # PID controller for horizontal velocity
        self.integral_vx = 0.0
        self.prev_vx = 0.0
        self.kp_vx = 1.1
        self.ki_vx = 0.09
        self.kd_vx = 0.32
        self.max_integral_vx = 1.5
        
        # PID controller for angle
        self.integral_angle = 0.0
        self.prev_angle_error = 0.0
        self.kp_angle = 1.3
        self.ki_angle = 0.09
        self.kd_angle = 0.42
        self.max_integral_angle = 1.1
        
        self.landing_zone_width = 0.18
        self.landing_speed_limit = 0.12
        self.landing_angle_limit = 0.12
        self.min_thrust = 0.12
        self.max_thrust = 0.95
        
        # New parameters for improved control
        self.landing_pad_center = 0.0
        self.max_horizontal_drift = 0.09  # 9% of landing zone width
        self.max_descent_speed = 0.48
        self.stable_descent_speed = 0.30
        self.min_landing_altitude = 0.09
        self.max_landing_velocity = 0.14
        self.angle_stabilization_threshold = 0.09
        self.pre_land_altitude_adjusted = 0.38
        self.pre_land_speed_adjusted = 0.20
        self.landing_zone_tolerance = 0.05
        self.max_thrust_reduction = 0.50
        
        # Landing detection
        self.landed = False
        self.landing_detected = False
        self.landing_start_time = 0
        
        # Stabilization and control parameters
        self.stable_landing_threshold = 0.06
        self.landing_speed_threshold = 0.09
        self.landing_angle_threshold = 0.06
        
        # Thrust control
        self.min_main_thrust = 0.16
        self.max_main_thrust = 0.97
        self.thrust_reduction_start_altitude = 0.28
        self.thrust_reduction_end_altitude = 0.06
        
    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg0_contact, leg1_contact = state
        
        # Detect if we've landed
        if leg0_contact and leg1_contact:
            self.landed = True
            
        # Initialize actions
        main_thrust = 0
        side_thrust = 0
        
        # Prefer landing with legs touching
        if leg0_contact and leg1_contact:
            main_thrust = 0
            side_thrust = 0
            return 0
            
        # PID control for vertical velocity
        target_vy = -0.45
        error_vy = target_vy - vy
        self.integral_vy += error_vy
        self.integral_vy = np.clip(self.integral_vy, -self.max_integral_vy, self.max_integral_vy)
        derivative_vy = error_vy - self.prev_vy
        thrust_vy = self.kp_vy * error_vy + self.ki_vy * self.integral_vy + self.kd_vy * derivative_vy
        self.prev_vy = error_vy
        
        # PID control for horizontal velocity
        target_vx = 0.0
        error_vx = target_vx - vx
        self.integral_vx += error_vx
        self.integral_vx = np.clip(self.integral_vx, -self.max_integral_vx, self.max_integral_vx)
        derivative_vx = error_vx - self.prev_vx
        thrust_vx = self.kp_vx * error_vx + self.ki_vx * self.integral_vx + self.kd_vx * derivative_vx
        self.prev_vx = error_vx
        
        # PID control for angle
        target_angle = 0.0
        error_angle = target_angle - angle
        self.integral_angle += error_angle
        self.integral_angle = np.clip(self.integral_angle, -self.max_integral_angle, self.max_integral_angle)
        derivative_angle = error_angle - self.prev_angle_error
        thrust_angle = self.kp_angle * error_angle + self.ki_angle * self.integral_angle + self.kd_angle * derivative_angle
        self.prev_angle_error = error_angle
        
        # Calculate required thrust
        if y > self.min_altitude:
            # Apply vertical thrust based on PID
            thrust_vy = np.clip(thrust_vy, -self.max_thrust, self.max_thrust)
            
            # Reduce thrust gradually as we approach landing
            altitude_ratio = (y - self.thrust_reduction_end_altitude) / (self.thrust_reduction_start_altitude - self.thrust_reduction_end_altitude)
            thrust_reduction = np.clip(altitude_ratio, 0.0, 1.0)
            thrust_vy *= thrust_reduction
            
            # Apply thrust based on vertical velocity
            if thrust_vy > 0.35:
                main_thrust = 1
            elif thrust_vy < -0.35:
                main_thrust = 0
            else:
                main_thrust = 0
                
            # Apply horizontal thrust based on PID
            if abs(vx) > 0.12:
                if vx > 0.12:
                    side_thrust = 1
                elif vx < -0.12:
                    side_thrust = 3
                    
            # Apply angular thrust based on PID
            if abs(angle) > 0.06:
                if angular_velocity > 0.12:
                    side_thrust = 3
                elif angular_velocity < -0.12:
                    side_thrust = 1
                else:
                    if angle > 0.06:
                        side_thrust = 3
                    elif angle < -0.06:
                        side_thrust = 1
                        
        # Fine-tune for landing
        if y < 0.10 and abs(vy) < 0.10 and abs(x) < 0.10 and abs(vx) < 0.10:
            # Try to land gently with minimal thrust
            main_thrust = 0
            if abs(angle) > 0.06:
                # Correct orientation before landing
                if angle > 0:
                    side_thrust = 3
                else:
                    side_thrust = 1
                    
        # If we're close to landing pad and moving slowly, try to land gently
        if abs(x) < 0.06 and abs(vx) < 0.06 and abs(y) < 0.04 and abs(vy) < 0.04:
            main_thrust = 0
            side_thrust = 0
            
        # Anti-oscillation logic
        if abs(vy) > 0.32 and abs(y) < 0.20:
            if vy > 0.32:
                main_thrust = 0
            elif vy < -0.32:
                main_thrust = 1
                
        # Stabilize during descent
        if abs(vy) > self.stabilize_threshold and abs(angle) > 0.12:
            if angle > 0.12:
                side_thrust = 3
            elif angle < -0.12:
                side_thrust = 1
                
        # Pre-landing throttle adjustment
        if y < self.pre_land_altitude_adjusted and abs(vy) > self.pre_land_speed_adjusted:
            main_thrust = int(main_thrust * self.pre_land_thrust)
            
        # Horizontal stabilization
        if abs(x) > self.max_horizontal_drift and abs(vx) > 0.06:
            if x > self.max_horizontal_drift:
                side_thrust = 1  # Fire left thruster to correct right drift
            elif x < -self.max_horizontal_drift:
                side_thrust = 3  # Fire right thruster to correct left drift
                
        # Vertical velocity damping
        if abs(vy) > 0.12 and y < 0.50:
            if vy > 0.12:
                main_thrust = 0  # Reduce main thrust to prevent hard landing
            elif vy < -0.12:
                main_thrust = 1
                
        # Safe landing zone control
        if y < self.safe_landing_altitude and abs(vy) < self.safe_landing_speed:
            # Stabilize position and reduce thrust
            if abs(x) > self.land_zone_width:
                if x > 0:
                    side_thrust = 1
                else:
                    side_thrust = 3
            if abs(vy) > self.max_landing_speed:
                main_thrust = 0
            elif abs(vy) < self.max_landing_speed * 0.5:
                main_thrust = 1
                
        # Angle stabilization
        if abs(angle) > self.max_landing_angle:
            if angle > self.max_landing_angle:
                side_thrust = 3
            elif angle < -self.max_landing_angle:
                side_thrust = 1
                
        # Final stabilization near ground
        if y < 0.06:
            # Reduce main thrust to prevent bounce
            main_thrust = 0
            # Apply small upward thrust to stabilize
            if abs(vy) > 0.06:
                main_thrust = 1
                
        # Apply thrust if needed
        if main_thrust == 1:
            return 2  # Main engine
            
        if side_thrust == 1:
            return 1  # Left engine
        elif side_thrust == 3:
            return 3  # Right engine
            
        # Default action
        return 0