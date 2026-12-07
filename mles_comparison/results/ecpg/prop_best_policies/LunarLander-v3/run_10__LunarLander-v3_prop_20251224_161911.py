import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.target_x = 0.0
        self.target_y = 0.0
        self.target_vx = 0.0
        self.target_vy = -0.15
        self.target_angle = 0.0
        self.target_angular_velocity = 0.0
        
    def __call__(self, state):
        # Extract state components
        x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact = state
        
        # Determine if we should fire main engine
        main_thrust = 0
        
        # Control descent speed based on altitude and velocity
        if y > 0.9:
            # High altitude: gentle descent
            if abs(vy) > 0.7:
                main_thrust = 0  # Reduce thrust to slow down
            else:
                main_thrust = 0  # Maintain low thrust
        elif y < 0.9 and y > 0.4:
            # Mid descent: stabilize
            if abs(vy) > 0.4:
                main_thrust = 1  # Apply some thrust to slow descent
            else:
                main_thrust = 0  # Minimal thrust
        elif y < 0.4:
            # Final approach: precise control
            if abs(vy) > 0.15:
                main_thrust = 1  # Apply thrust to slow descent
            elif abs(vy) < 0.07:
                main_thrust = 0  # Stop thrusting
            else:
                main_thrust = 0  # Maintain current state
                
        # Side thrust for orientation control
        side_thrust = 0
        # Stabilize angle and angular velocity
        if abs(angle) > 0.06:
            if abs(angular_velocity) > 0.07:
                # Angular velocity is high, counteract it
                if angular_velocity > 0:
                    side_thrust = 2  # Fire right side thruster
                else:
                    side_thrust = 1  # Fire left side thruster
            else:
                # Angle is high but angular velocity is low, correct angle
                if angle > 0:
                    side_thrust = 2  # Fire right side thruster
                else:
                    side_thrust = 1  # Fire left side thruster
        elif abs(x) > 0.02 and abs(vx) > 0.02:
            # Horizontal position is off, correct with side thrusters
            if x > 0:
                side_thrust = 2  # Fire right side thruster
            else:
                side_thrust = 1  # Fire left side thruster
        else:
            side_thrust = 0  # No need for side thrust
            
        # Choose action based on conditions
        action = 0
        if main_thrust == 1:
            action = 2  # Fire main engine
        elif side_thrust == 1:
            action = 1  # Fire left side thruster
        elif side_thrust == 2:
            action = 3  # Fire right side thruster
        else:
            action = 0  # Do nothing
            
        # Adjust action based on landing conditions
        if leg1_contact or leg2_contact:
            if abs(vy) > 0.35 or abs(vx) > 0.35 or abs(angle) > 0.25:
                action = 0  # Don't thrust when landed
            else:
                action = 0  # No action needed when landed safely
                
        return int(action)