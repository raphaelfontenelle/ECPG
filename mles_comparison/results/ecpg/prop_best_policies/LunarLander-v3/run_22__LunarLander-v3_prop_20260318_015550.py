import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp_x = 2.0
        self.kp_y = 1.8
        self.kp_angle = 1.9
        self.kp_vx = 1.3
        self.kp_vy = 0.9
        self.kd_x = 1.1
        self.kd_y = 0.7
        self.kd_angle = 1.3
        self.kd_vx = 0.3
        self.kd_vy = 0.4
        
    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg0_contact, leg1_contact = state
        
        # Landing target
        target_x = 0.0
        target_y = 0.0
        target_vx = 0.0
        target_vy = 0.0
        target_angle = 0.0
        
        # Control parameters
        Kp_x = self.kp_x
        Kp_y = self.kp_y
        Kp_angle = self.kp_angle
        Kp_vx = self.kp_vx
        Kp_vy = self.kp_vy
        Kd_x = self.kd_x
        Kd_y = self.kd_y
        Kd_angle = self.kd_angle
        Kd_vx = self.kd_vx
        Kd_vy = self.kd_vy
        
        # Determine if we should fire main engine
        main_thrust = 0
        
        # If close to ground and moving fast, fire main engine to slow down
        if y < 0.8 and abs(vy) > 0.5:
            main_thrust = 1
            
        # If close to ground and moving slowly, stop main engine
        if y < 0.2 and abs(vy) < 0.03:
            main_thrust = 0
            
        # If legs are touching, stop main engine
        if leg0_contact or leg1_contact:
            main_thrust = 0
            
        # Determine side thrust based on horizontal position and velocity
        side_thrust = 0
        
        # PID-like control for horizontal position and velocity
        error_x = target_x - x
        error_vx = target_vx - vx
        
        # Adjust for angle
        error_angle = target_angle - angle
        
        # Prefer to land upright with minimal fuel usage
        if leg0_contact or leg1_contact:
            main_thrust = 0  # Stop main thrust when legs are touching
            
        # During high-speed descent, avoid side thrusters to prevent rotation
        if y > 0.7 and abs(vy) > 0.6:
            side_thrust = 0
        elif abs(error_angle) > 0.25 and abs(angular_velocity) > 0.15:
            # Correct orientation only when needed
            if error_angle > 0:
                side_thrust = 2  # Fire left thruster
            else:
                side_thrust = 3  # Fire right thruster
        elif abs(error_x) > 0.12:
            # Correct horizontal position
            if error_x < 0 and vx > 0:
                side_thrust = 2  # Fire left thruster
            elif error_x > 0 and vx < 0:
                side_thrust = 3  # Fire right thruster
        elif abs(error_vx) > 0.25:
            # Correct horizontal velocity
            if error_vx < 0:
                side_thrust = 2  # Fire left thruster
            else:
                side_thrust = 3  # Fire right thruster
        elif abs(angular_velocity) > 0.25:
            # Dampen angular velocity
            if angular_velocity > 0:
                side_thrust = 2  # Fire left thruster
            else:
                side_thrust = 3  # Fire right thruster
                
        # Choose action based on conditions
        if main_thrust == 1:
            action = 2  # Main engine on
        elif side_thrust == 2:
            action = 1  # Left thruster
        elif side_thrust == 3:
            action = 3  # Right thruster
        else:
            action = 0  # No thrust
            
        return int(action)