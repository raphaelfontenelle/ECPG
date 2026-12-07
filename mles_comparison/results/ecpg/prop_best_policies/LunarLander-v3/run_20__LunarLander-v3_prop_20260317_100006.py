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
        self.prev_vy = 0.0
        self.prev_angle = 0.0
        self.landing_threshold = 0.1
        self.max_altitude = 1.6
        self.min_altitude = 0.03
        self.max_horizontal_velocity = 0.25
        self.max_vertical_velocity = 0.35
        self.max_angle = 0.12
        self.thrust_threshold = 0.08
        self.angle_threshold = 0.06
        self.pid_angle = PIDController(1.2, 0.06, 0.20)
        self.pid_vy = PIDController(1.6, 0.09, 0.22)
        self.pid_vx = PIDController(1.0, 0.07, 0.15)
        self.pid_x = PIDController(1.0, 0.07, 0.15)
        self.landing_phase = False
        self.stable_landing = False
        self.thrust_timer = 0
        self.max_thrust_time = 25
        self.landing_zone_width = 0.2
        self.landing_zone_height = 0.15
        self.safe_landing_speed = 0.15
        self.safe_landing_angle = 0.07
        self.landing_altitude_threshold = 0.14
        self.landing_velocity_threshold = 0.18
        self.landing_angle_threshold = 0.07
        self.flag_width = 0.2
        self.landing_zone_center = 0.0
        self.landing_zone_left = -self.flag_width / 2
        self.landing_zone_right = self.flag_width / 2
        
    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact = state
        
        # Detect landing phase
        if y < 0.19 and abs(vy) < 0.11:
            self.landing_phase = True
            
        # Determine desired vertical velocity based on altitude
        desired_vy = 0.0
        if y > self.max_altitude:
            desired_vy = -1.0
        elif y > self.min_altitude:
            desired_vy = -0.6
        else:
            desired_vy = -0.28
            
        # Adjust for extreme velocities
        if abs(vy) > self.max_vertical_velocity:
            desired_vy = -1.2
        elif abs(vy) < 0.015 and y < 0.11:
            desired_vy = -0.05
            
        # Vertical thrust control using PID
        main_thrust = 0
        if abs(vy) > 0.55:
            main_thrust = 1
        elif abs(vy) < 0.055 and abs(angle) < 0.035:
            main_thrust = 0
        else:
            main_thrust = 0
            
        # Angle control to keep upright
        angle_control = 0
        if abs(angle) > self.max_angle:
            if angle > 0:
                angle_control = 3  # Fire right thruster
            else:
                angle_control = 1  # Fire left thruster
                
        # Horizontal control with proportional correction
        side_thrust = 0
        if abs(x) > 0.12:
            if x < 0:
                side_thrust = 3  # Fire right thruster
            else:
                side_thrust = 1  # Fire left thruster
        elif abs(vx) > 0.12:
            if vx < 0:
                side_thrust = 3  # Fire right thruster
            else:
                side_thrust = 1  # Fire left thruster
                
        # Combine control signals with priority
        if main_thrust == 1:
            action = 2  # Fire main engine
        elif angle_control == 1:
            action = 1  # Fire left thruster
        elif angle_control == 3:
            action = 3  # Fire right thruster
        elif side_thrust == 1:
            action = 1  # Fire left thruster
        elif side_thrust == 3:
            action = 3  # Fire right thruster
        else:
            action = 0  # Do nothing
            
        # Ensure action is within valid range
        action = max(0, min(3, action))
        
        # Prevent oscillations near landing
        if y < 0.19 and abs(angle) > 0.08:
            if abs(vx) < 0.025 and abs(vy) < 0.025:
                action = 0  # Stop all thrusters for stability
                
        # Limit side-thruster usage to prevent overshoot
        if action in [1, 3]:
            self.thrust_timer += 1
            if self.thrust_timer > self.max_thrust_time:
                action = 0
                self.thrust_timer = 0
        else:
            self.thrust_timer = 0
            
        # Early main thrust to control descent
        if y > 0.8 and abs(vy) > 0.5:
            action = 2  # Fire main engine
            
        # Stabilize before landing
        if y < 0.2 and abs(vy) < 0.2:
            if abs(angle) > self.safe_landing_angle:
                if angle > 0:
                    action = 1  # Fire left thruster
                else:
                    action = 3  # Fire right thruster
            elif abs(vx) > 0.1:
                if vx < 0:
                    action = 3  # Fire right thruster
                else:
                    action = 1  # Fire left thruster
                    
        # Prevent hard landing
        if y < 0.05 and abs(vy) > self.safe_landing_speed:
            action = 2  # Fire main engine
            
        # Reduce side thruster usage near landing zone
        if abs(x) < 0.1 and y < 0.2:
            if action in [1, 3]:
                action = 0
                
        # Adjust vertical thrust based on proximity to landing
        if y < self.landing_altitude_threshold:
            if abs(vy) > self.landing_velocity_threshold:
                action = 2  # Fire main engine to slow down
                
        # Prevent overshoot near landing
        if y < 0.05 and abs(vy) > 0.1:
            action = 2  # Fire main engine
            
        # Final stabilization
        if y < 0.1 and abs(vy) < 0.1:
            if abs(angle) > 0.05:
                if angle > 0:
                    action = 1  # Fire left thruster
                else:
                    action = 3  # Fire right thruster
                    
        return int(action)

class PIDController:
    def __init__(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral = 0.0
        self.previous_error = 0.0
        
    def __call__(self, error):
        self.integral += error
        derivative = error - self.previous_error
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        self.previous_error = error
        return output