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
        self.threshold = 0.1
        self.prev_angle = 0.0
        self.prev_vy = 0.0
        self.integral_vy = 0.0
        self.integral_angle = 0.0
        self.kp_vy = 3.0
        self.ki_vy = 0.03
        self.kd_vy = 1.5
        self.kp_angle = 5.0
        self.ki_angle = 0.02
        self.kd_angle = 1.1
        self.prev_vx = 0.0
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.prev_angular_velocity = 0.0
        self.prev_leg_left = 0
        self.prev_leg_right = 0
        self.landed = False
        self.landing_zone = 0.1
        self.stabilization_zone = 0.2
        self.max_horizontal_velocity = 0.5
        self.max_vertical_velocity = 0.5
        self.thrust_reduction_threshold = 0.3
        self.deadband = 0.05
        self.max_angular_velocity = 0.5
        self.min_landing_height = 0.15
        self.max_landing_height = 0.3
        self.terminal_descent_height = 0.1
        self.terminal_descent_velocity = 0.06
        
    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg_left, leg_right = state
        
        # Track landing
        if leg_left == 1 or leg_right == 1:
            self.landed = True
            
        # PID control for vertical velocity
        self.integral_vy += vy
        derivative_vy = vy - self.prev_vy
        pid_vy = self.kp_vy * vy + self.ki_vy * self.integral_vy + self.kd_vy * derivative_vy
        self.prev_vy = vy
        
        # PID control for angle
        self.integral_angle += angle
        derivative_angle = angle - self.prev_angle
        pid_angle = self.kp_angle * angle + self.ki_angle * self.integral_angle + self.kd_angle * derivative_angle
        self.prev_angle = angle
        
        # Determine if we should fire main engine
        main_thrust = 0
        
        # Control based on proximity to ground
        if y < self.terminal_descent_height and abs(vy) < self.terminal_descent_velocity:
            main_thrust = 0
        elif y < self.min_landing_height and abs(vy) < 0.05:
            main_thrust = 0
        elif y < self.max_landing_height and abs(vy) > 0.2:
            main_thrust = 1
        elif y < self.thrust_reduction_threshold and abs(vy) > 0.1:
            main_thrust = 1
        elif y < 0.15 and abs(vy) > 0.1:
            main_thrust = 1
        elif y < 0.3 and abs(vy) > 0.2:
            main_thrust = 1
        elif y < 0.5 and abs(vy) > 0.3:
            main_thrust = 1
        elif y < 0.8 and abs(vy) > 0.5:
            main_thrust = 1
        else:
            main_thrust = 0
            
        # Terminal descent phase - reduce main thrust when close to ground
        if y < self.terminal_descent_height and abs(vy) < self.terminal_descent_velocity:
            main_thrust = 0
            
        # Prevent bounce by limiting vertical velocity
        if y < 0.05 and abs(vy) > 0.1:
            main_thrust = 1
            
        # Soft landing phase
        if y < self.terminal_descent_height and abs(vy) < self.terminal_descent_velocity:
            if abs(angle) < 0.06:
                main_thrust = 0
                
        # Side thrusters for stabilization
        side_thrust = 0
        
        # Prevent oscillation during final descent
        if y < self.stabilization_zone and abs(angular_velocity) > self.max_angular_velocity:
            if angular_velocity > 0:
                side_thrust = 3
            else:
                side_thrust = 2
        elif abs(angle) > 0.20:
            if angle > 0:
                side_thrust = 3
            else:
                side_thrust = 2
        elif abs(angle) > 0.08:
            # Only correct angle if we're not too close to ground
            if y > self.stabilization_zone:
                if angle > 0:
                    side_thrust = 3
                else:
                    side_thrust = 2
                    
        # Adjust for lateral position with deadband
        if abs(x) > self.deadband and y < 0.5:
            if x > 0:
                side_thrust = 1
            else:
                side_thrust = 3
                
        # Handle oscillation with velocity feedback
        if abs(vx) > self.max_horizontal_velocity and abs(x) > 0.05:
            if vx > 0:
                side_thrust = 1
            else:
                side_thrust = 3
                
        # Prefer main thrust over side thrust if both are needed
        if main_thrust == 1:
            side_thrust = 0
            
        # Ensure stable landing by using side thrusters to counteract tilt
        if y < self.terminal_descent_height and abs(angle) > 0.06:
            if angle > 0:
                side_thrust = 3
            else:
                side_thrust = 2
                
        # Add more precise control for landing
        if y < self.terminal_descent_height:
            if abs(vy) < 0.05:
                main_thrust = 0
            elif abs(vy) < 0.1:
                main_thrust = 0
            else:
                main_thrust = 1
                
        # Adjust side thrust for stabilization
        if y < self.terminal_descent_height and abs(angle) > 0.05:
            if angle > 0:
                side_thrust = 3
            else:
                side_thrust = 2
                
        # Implement improved landing logic
        if y < self.stabilization_zone and abs(vy) < 0.15 and abs(angle) < 0.1:
            main_thrust = 0
            
        # Final determination of action
        action = 0
        if main_thrust == 1:
            action = 2
        elif side_thrust == 2:
            action = 1
        elif side_thrust == 3:
            action = 3
            
        return int(action)