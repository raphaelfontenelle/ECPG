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
        self.max_altitude = 1.5
        self.min_altitude = 0.05
        self.landing_zone_width = 0.1
        self.stable_angle_threshold = 0.03
        self.stable_velocity_threshold = 0.03
        self.max_angle = 0.15
        self.max_vx = 0.08
        self.max_vy = 0.08
        self.altitude_threshold = 0.2
        self.velocity_threshold = 0.05
        self.angle_threshold = 0.1
        self.landing_zone_width = 0.1
        self.prev_vy = 0.0
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.integral_vy = 0.0
        self.integral_x = 0.0
        self.kp_vy = 3.0
        self.ki_vy = 0.5
        self.kd_vy = 1.0
        self.kp_x = 2.5
        self.ki_x = 0.3
        self.kd_x = 0.8
        self.max_thrust = 1.0
        self.min_thrust = 0.0
        self.landing_zone_tolerance = 0.01
        self.safe_landing_velocity = 0.015
        self.safe_landing_angle = 0.015
        self.altitude_control_threshold = 0.18
        self.angle_control_threshold = 0.06
        self.max_lateral_velocity = 0.025
        self.min_altitude_for_thrust = 0.35
        self.main_thrust_active = False
        self.side_thrust_active = False
        self.landing_detected = False
        self.landed = False
        self.prev_angle = 0.0
        self.prev_vx = 0.0
        self.prev_vy = 0.0
        self.integral_angle = 0.0
        self.kp_angle = 2.0
        self.ki_angle = 0.1
        self.kd_angle = 1.0

    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg0_contact, leg1_contact = state
        
        # Initialize actions
        main_thrust = 0
        side_thrust = 0
        
        # PID control for vertical velocity
        error_vy = -vy  # Target is to reduce vertical velocity to near zero
        self.integral_vy += error_vy * 0.05  # dt = 0.05
        derivative_vy = (vy - self.prev_vy) / 0.05
        thrust_vy = self.kp_vy * error_vy + self.ki_vy * self.integral_vy + self.kd_vy * derivative_vy
        thrust_vy = np.clip(thrust_vy, self.min_thrust, self.max_thrust)
        self.prev_vy = vy
        
        # PID control for horizontal position
        error_x = -x  # Target is to reduce horizontal displacement to zero
        self.integral_x += error_x * 0.05
        derivative_x = (x - self.prev_x) / 0.05
        thrust_x = self.kp_x * error_x + self.ki_x * self.integral_x + self.kd_x * derivative_x
        thrust_x = np.clip(thrust_x, -self.max_thrust, self.max_thrust)
        self.prev_x = x
        
        # PID control for angle
        error_angle = -angle
        self.integral_angle += error_angle * 0.05
        derivative_angle = (angle - self.prev_angle) / 0.05
        thrust_angle = self.kp_angle * error_angle + self.ki_angle * self.integral_angle + self.kd_angle * derivative_angle
        thrust_angle = np.clip(thrust_angle, -self.max_thrust, self.max_thrust)
        self.prev_angle = angle
        
        # Determine main thrust based on altitude and vertical velocity
        if y < 0.05 and abs(vy) < self.safe_landing_velocity:
            main_thrust = 0
        elif y < 0.1 and abs(vy) > 0.05:
            main_thrust = 1
        elif y < 0.3 and abs(vy) > 0.05:
            main_thrust = 1
        elif y < 0.5 and abs(vy) > 0.02:
            main_thrust = 1
        elif abs(vy) > 0.05 and y > 0.05:
            main_thrust = 1
        elif abs(vy) > 0.02 and y > 0.05:
            main_thrust = 1
        else:
            main_thrust = 0
            
        # Adjust main thrust based on PID control
        if y < 0.3 and abs(vy) > 0.05:
            main_thrust = int(thrust_vy > 0.1)
        elif y < 0.1 and abs(vy) > 0.05:
            main_thrust = int(thrust_vy > 0.2)
        elif y < 0.05:
            main_thrust = 0
            
        # Side thrust for angle stabilization
        if abs(angle) > 0.08 and abs(vy) > 0.02:
            if angle > 0:
                side_thrust = 2
            else:
                side_thrust = 1
        elif abs(angle) > 0.04 and abs(vy) > 0.01:
            if angle > 0:
                side_thrust = 2
            else:
                side_thrust = 1
        elif abs(angle) > 0.02 and abs(vy) < 0.01:
            if angle > 0:
                side_thrust = 2
            else:
                side_thrust = 1
                
        # Lateral stabilization
        if abs(x) > 0.03 and abs(vx) > 0.03 and y < 0.2:
            if x < 0:
                side_thrust = 2
            else:
                side_thrust = 1
        elif abs(x) > 0.01 and abs(vx) > 0.01 and y < 0.1:
            if x < 0:
                side_thrust = 2
            else:
                side_thrust = 1
                
        # Reduce side thrust near landing
        if y < 0.05 and abs(x) < 0.02:
            side_thrust = 0
            
        # Fine-tune landing behavior
        if y < 0.08 and abs(vy) < self.safe_landing_velocity and abs(angle) < self.safe_landing_angle:
            main_thrust = 0
            
        # Stop side thrusters when close to landing zone
        if abs(x) < self.landing_zone_tolerance and y < 0.05:
            side_thrust = 0
            
        # Prevent oscillation near ground
        if y < 0.05 and abs(vy) > 0.01:
            main_thrust = 0
            
        # Land only when both legs are touching
        if leg0_contact == 1 and leg1_contact == 1:
            self.landed = True
            
        # Action mapping
        if main_thrust == 1 and side_thrust == 1:
            action = 2
        elif main_thrust == 1 and side_thrust == 2:
            action = 3
        elif main_thrust == 1:
            action = 1
        elif side_thrust == 1:
            action = 2
        elif side_thrust == 2:
            action = 3
        else:
            action = 0
            
        # Ensure action is within valid range
        action = max(0, min(3, action))
        
        return int(action)