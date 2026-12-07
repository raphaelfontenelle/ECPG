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
        self.prev_angle = 0.0
        self.prev_vy = 0.0
        self.integral_angle = 0.0
        self.integral_vy = 0.0
        self.prev_time = 0.0
        
    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg_left, leg_right = state
        
        # Landing phase detection
        landing_phase = y < 0.5
        
        # Vertical control with modified thresholds and gains
        main_thrust = 0
        if y > 0.5:
            # Early descent control with modified thresholds
            if abs(vy) > 1.0:
                main_thrust = 1
            elif abs(vy) > 0.7 and y > 0.7:
                main_thrust = 1
        elif y <= 0.5 and abs(vy) > 0.1:
            # Fine-tune descent near ground
            main_thrust = 1
        else:
            # Stop main thrust when close to ground
            main_thrust = 0
            
        # PID-like pitch control with adjusted gains
        target_angle = 0.0
        kp_angle = 4.0
        ki_angle = 0.2
        kd_angle = 1.0
        
        error_angle = angle - target_angle
        self.integral_angle += error_angle * 0.1
        self.integral_angle = np.clip(self.integral_angle, -1.0, 1.0)
        derivative_angle = angular_velocity
        
        control_angle = kp_angle * error_angle + ki_angle * self.integral_angle - kd_angle * derivative_angle
        control_angle = np.clip(control_angle, -0.8, 0.8)
        
        # Side thrust based on horizontal position and velocity with modified sensitivity
        side_thrust = 0
        if abs(x) > 0.1:
            if x > 0:
                side_thrust = 3
            else:
                side_thrust = 2
                
        # Adjust side thrust based on angle control with tighter tolerance
        if abs(control_angle) > 0.1 and abs(x) > 0.1:
            if control_angle > 0:
                side_thrust = 3
            else:
                side_thrust = 2
                
        # Prefer main thrust over side thrust when both are needed
        if main_thrust == 1:
            side_thrust = 0
            
        # Prefer landing with legs touching
        if leg_left == 1 and leg_right == 1:
            main_thrust = 0
            side_thrust = 0
            
        # Prevent excessive drift during landing
        if landing_phase and abs(vx) > 0.03:
            if vx > 0:
                side_thrust = 2
            else:
                side_thrust = 3
                
        # Choose action based on priority
        if main_thrust == 1:
            action = 2
        elif side_thrust == 2:
            action = 1
        elif side_thrust == 3:
            action = 3
        else:
            action = 0
            
        return int(action)