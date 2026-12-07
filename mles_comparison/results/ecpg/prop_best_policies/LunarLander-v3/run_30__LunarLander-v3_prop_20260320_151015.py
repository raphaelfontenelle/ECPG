import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.target_x = 0.0
        self.target_y = 0.0
        self.target_vx = 0.0
        self.target_vy = -0.1
        self.target_angle = 0.0
        self.thresholds = {
            'distance': 0.25,
            'velocity': 0.25,
            'angle': 0.02
        }
        self.main_thrust_gain = 1.0
        self.side_thrust_gain = 1.4
        self.landing_zone_x = 0.0
        self.landing_zone_width = 0.4
        self.max_horizontal_velocity = 0.3
        self.max_vertical_velocity = 0.4
        self.min_distance_to_landing_zone = 0.15
        self.prev_action = 0
        self.prev_y = 0.0
        self.prev_vy = 0.0
        self.prev_x = 0.0
        self.prev_vx = 0.0
        self.integral_vy = 0.0
        self.integral_vx = 0.0
        self.prev_error_vy = 0.0
        self.prev_error_vx = 0.0
        self.pid_vy_kp = 2.0
        self.pid_vy_ki = 0.2
        self.pid_vy_kd = 0.35
        self.pid_vx_kp = 1.0
        self.pid_vx_ki = 0.1
        self.pid_vx_kd = 0.25
        self.thrust_reduction_factor = 0.5
        self.max_thrust_duration = 10
        self.thrust_counter = 0
        self.landed = False
        self.landing_detected = False
        self.landing_counter = 0
        self.stabilize_counter = 0
        
    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact = state
        
        # Initialize actions
        main_thrust = 0
        side_thrust = 0
        
        # PID controller for vertical velocity
        error_vy = self.target_vy - vy
        self.integral_vy += error_vy
        derivative_vy = error_vy - self.prev_error_vy
        pid_vy = self.pid_vy_kp * error_vy + self.pid_vy_ki * self.integral_vy + self.pid_vy_kd * derivative_vy
        self.prev_error_vy = error_vy
        
        # PID controller for horizontal velocity
        error_vx = self.target_vx - vx
        self.integral_vx += error_vx
        derivative_vx = error_vx - self.prev_error_vx
        pid_vx = self.pid_vx_kp * error_vx + self.pid_vx_ki * self.integral_vx + self.pid_vx_kd * derivative_vx
        self.prev_error_vx = error_vx
        
        # Landing detection
        if leg1_contact or leg2_contact:
            self.landing_detected = True
            self.landing_counter += 1
        else:
            self.landing_counter = 0
            
        # Early horizontal correction
        if abs(x) > 0.15 and y < 0.6:
            if x > 0:
                side_thrust = 2  # Fire right
            else:
                side_thrust = 3  # Fire left
                
        # Vertical thrust control
        if y < 0.4 and abs(vy) > 0.3:
            main_thrust = 1
        elif y < 0.35 and abs(vy) > 0.25:
            main_thrust = 1
        elif y < 0.3 and abs(vy) > 0.2:
            main_thrust = 1
        elif y < 0.25 and abs(vy) > 0.15:
            main_thrust = 1
        elif y < 0.2 and abs(vy) > 0.1:
            main_thrust = 1
        elif y < 0.15 and abs(vy) > 0.08:
            main_thrust = 1
        elif y < 0.1 and abs(vy) > 0.06:
            main_thrust = 1
        elif y < 0.08 and abs(vy) > 0.05:
            main_thrust = 1
        elif y < 0.05 and abs(vy) > 0.04:
            main_thrust = 1
            
        # Adjust thrust based on PID values
        if abs(vy) > 0.2 and y < 0.7:
            if pid_vy > 0.15:
                main_thrust = 1
            elif pid_vy < -0.15:
                main_thrust = 0
        elif abs(vy) < 0.15 and y < 0.4:
            main_thrust = 1
            
        # Angle stabilization
        if abs(angle) > 0.07:
            if angle > 0:
                side_thrust = 2  # Fire right
            else:
                side_thrust = 3  # Fire left
                
        # Prevent oscillations by reducing thrust when approaching landing
        if abs(y - self.prev_y) < 0.01 and abs(vy - self.prev_vy) < 0.01 and abs(vy) > 0.12:
            # If oscillating, reduce thrust
            main_thrust = 0
            
        # Avoid overshooting
        if abs(y) < 0.1 and abs(vy) > 0.12 and abs(x) < 0.1:
            # Near ground, reduce thrust
            main_thrust = 0
            
        # Prevent aggressive horizontal movement when near ground
        if abs(y) < 0.1 and abs(vy) < 0.12 and abs(x) > 0.1:
            # Near landing, correct horizontally
            if x > 0:
                side_thrust = 2  # Fire right
            else:
                side_thrust = 3  # Fire left
                
        # Adjust thrusts to be more conservative
        if abs(x) < 0.03 and abs(vx) < 0.03 and abs(y) < 0.03:
            # Very close to target, reduce side thrust
            side_thrust = 0
            
        # Early thrust reduction to avoid hard landing
        if y < 0.1 and abs(vy) > 0.15:
            main_thrust = 1
            
        # Stabilize when close to landing
        if abs(y) < 0.05 and abs(vy) < 0.08 and abs(angle) < 0.05:
            main_thrust = 1
            side_thrust = 0
            
        # Emergency stabilization
        if abs(vy) > 0.3 and y < 0.3:
            main_thrust = 1
            
        # Choose action based on priority
        action = 0  # No thrust
        if main_thrust == 1:
            action = 2  # Main engine
        elif side_thrust == 2:
            action = 3  # Right thruster
        elif side_thrust == 3:
            action = 1  # Left thruster
            
        # Ensure action is valid integer between 0-3
        action = int(max(0, min(3, action)))
        
        # Store previous state
        self.prev_y = y
        self.prev_vy = vy
        self.prev_x = x
        self.prev_vx = vx
        
        return action