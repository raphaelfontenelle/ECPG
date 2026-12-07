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
        self.thresholds = {
            'vertical_distance': 0.25,
            'horizontal_distance': 0.12,
            'velocity_magnitude': 0.25,
            'angle': 0.08
        }
        self.prev_vy = 0.0
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.prev_angle = 0.0
        self.landing_phase = False
        self.stabilizing = False
        self.emergency_landing = False
        self.pid_integral_vy = 0.0
        self.pid_integral_x = 0.0
        self.prev_error_vy = 0.0
        self.prev_error_x = 0.0
        self.landing_started = False
        self.prev_landing_y = 1.0
        
    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact = state
        
        # PID controller for vertical velocity
        target_vy = -0.55
        kp_vy = 3.5
        ki_vy = 0.4
        kd_vy = 1.2
        error_vy = target_vy - vy
        self.pid_integral_vy += error_vy * 0.05
        self.pid_integral_vy = np.clip(self.pid_integral_vy, -2.0, 2.0)
        derivative_vy = (error_vy - self.prev_error_vy) / 0.05
        thrust_vy = kp_vy * error_vy + ki_vy * self.pid_integral_vy + kd_vy * derivative_vy
        thrust_vy = np.clip(thrust_vy, 0.0, 1.0)
        self.prev_error_vy = error_vy
        
        # PID controller for horizontal position
        kp_x = 2.5
        ki_x = 0.2
        kd_x = 0.8
        target_x = 0.0
        error_x = target_x - x
        self.pid_integral_x += error_x * 0.05
        self.pid_integral_x = np.clip(self.pid_integral_x, -1.0, 1.0)
        derivative_x = (error_x - self.prev_error_x) / 0.05
        thrust_x = kp_x * error_x + ki_x * self.pid_integral_x + kd_x * derivative_x
        thrust_x = np.clip(thrust_x, -1.0, 1.0)
        self.prev_error_x = error_x
        
        # Determine if we should fire main engine
        main_thrust = 0
        if y > 0.1 and abs(vy) > 0.1:
            if thrust_vy > 0.85:  # Need to slow down descent more aggressively
                main_thrust = 1
            elif vy > 0.1 and abs(vx) < 0.1:  # Rising, stop it
                main_thrust = 1
        elif abs(vy) < 0.025 and abs(vx) < 0.025 and y < 0.1:
            # Near landing, cut thrust to prevent bouncing
            main_thrust = 0
        elif abs(vy) > 0.75 and abs(x) < 0.25:
            # Emergency landing
            main_thrust = 1
        
        # Determine if we should fire side thrusters
        side_thrust = 0
        if abs(x) > 0.07 and abs(vy) > 0.1:
            if x < -0.015:  # Move right
                side_thrust = 2
            elif x > 0.015:  # Move left
                side_thrust = 1
        
        # Stabilization logic
        if abs(angle) > 0.2 and abs(angular_velocity) > 0.07:
            # Counteract rotation with side thrusters
            if angular_velocity > 0:
                side_thrust = 1  # Fire left
            else:
                side_thrust = 2  # Fire right
        
        # Prevent side thrusters during initial descent
        if abs(vy) > 0.3 and abs(x) > 0.05 and abs(angle) < 0.1:
            side_thrust = 0
        
        # Emergency landing when falling too fast
        if abs(vy) > 0.75 and abs(x) < 0.25:
            main_thrust = 1
            side_thrust = 0
        
        # Proportional lateral control
        if abs(vy) < 0.15 and abs(x) > 0.05 and y < 0.2:
            if x < -0.015:
                side_thrust = 2  # Fire right
            elif x > 0.015:
                side_thrust = 1  # Fire left
        
        # Early descent slowdown
        if abs(vy) > 0.45 and y < 0.3:
            main_thrust = 1
        
        # Landing detection
        if not self.landing_started and y < 0.2:
            self.landing_started = True
            self.prev_landing_y = y
            
        # More precise landing control
        if self.landing_started:
            # Adjust thrust based on proximity to ground
            if y < 0.1 and abs(vy) > 0.2:
                main_thrust = 1
            elif y < 0.07 and abs(vy) > 0.12:
                main_thrust = 1
                
            # Ensure horizontal stability near landing
            if abs(x) > 0.05 and y < 0.15:
                if x < -0.015:
                    side_thrust = 2  # Fire right
                elif x > 0.015:
                    side_thrust = 1  # Fire left
                    
        # Final action selection
        action = 0  # No thrust
        
        # Main engine only
        if main_thrust == 1:
            action = 2
        # Side thrusters only
        elif side_thrust == 1:
            action = 1
        elif side_thrust == 2:
            action = 3
        # Both engines
        elif main_thrust == 1 and (side_thrust == 1 or side_thrust == 2):
            if abs(x) > 0.12:
                action = 3 if side_thrust == 2 else 1
            else:
                action = 2
        # Emergency landing
        elif abs(vy) > 0.75 and abs(x) < 0.25:
            action = 2
        
        # Ensure action is valid discrete value
        action = max(0, min(3, int(action)))
        
        return int(action)