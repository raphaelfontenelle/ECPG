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
        
    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg_left, leg_right = state
        
        # Initialize actions
        main_thrust = 0
        side_thrust = 0
        
        # Landing zone parameters
        target_x = 0.0
        target_y = 0.0
        target_vx = 0.0
        target_vy = -0.10  # Slightly slower descent
        target_angle = 0.0
        
        # Control parameters - adjusted for smoother control
        descent_threshold = 0.90
        landing_threshold = 0.12
        angle_threshold = 0.015
        velocity_threshold = 0.20
        max_velocity = 0.28
        stabilization_threshold = 0.005
        position_threshold = 0.06
        velocity_position_threshold = 0.09
        
        # Control logic with improved strategy
        # 1. Vertical control with early deceleration
        if y < descent_threshold and abs(vy) > velocity_threshold:
            main_thrust = 1
        elif y < landing_threshold and abs(vy) > 0.12:
            main_thrust = 1
        elif y < landing_threshold and abs(vy) > 0.09:
            main_thrust = 1
        elif y < 0.18 and abs(vy) > 0.22:
            main_thrust = 1
        elif y < 0.12 and abs(vy) > max_velocity:
            main_thrust = 1
            
        # 2. Horizontal control with proportional correction
        if abs(x) > position_threshold and abs(vx) < velocity_position_threshold:
            if x > 0:
                side_thrust = 3  # Fire right engine
            else:
                side_thrust = 2  # Fire left engine
                
        # 3. Angle correction
        if abs(angle) > angle_threshold:
            if angle > 0:
                side_thrust = 3  # Fire right engine
            else:
                side_thrust = 2  # Fire left engine
                
        # 4. Reduce thrust when close to landing
        if y < landing_threshold:
            main_thrust = 0
            
        # 5. Gentle landing
        if y < 0.04 and abs(vy) < 0.05 and abs(vx) < 0.05:
            main_thrust = 0
            
        # 6. Prevent oscillation
        if abs(x) < 0.006 and abs(vx) < 0.006:
            side_thrust = 0
            
        # 7. Prioritize landing position
        if abs(x) < 0.003 and abs(vx) < 0.003:
            side_thrust = 0
            
        # 8. Stabilization
        if abs(x) < stabilization_threshold and abs(vx) < stabilization_threshold:
            side_thrust = 0
            
        # 9. Gradual deceleration
        if y < 0.12 and abs(vy) > 0.18:
            main_thrust = 1
            
        # 10. Ensure main thrust is used when needed
        if y < 0.18 and abs(vy) > 0.22:
            main_thrust = 1
            
        # Choose action based on priority
        if main_thrust == 1:
            return 2  # Fire main engine
        elif side_thrust == 2:
            return 1  # Fire left engine
        elif side_thrust == 3:
            return 3  # Fire right engine
        else:
            return 0  # Do nothing