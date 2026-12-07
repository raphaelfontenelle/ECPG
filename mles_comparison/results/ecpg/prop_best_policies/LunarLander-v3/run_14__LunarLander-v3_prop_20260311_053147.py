import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.target_x = 0.0
        self.target_y = 0.0
        self.target_vx = 0.0
        self.target_vy = -0.3
        self.target_angle = 0.0
        
    def __call__(self, state):
        # Extract state components
        x, y, vx, vy, angle, angular_velocity, leg0_contact, leg1_contact = state
        
        # Landing zone is between x = -0.25 and x = 0.25
        # Target velocity is vx = 0, vy = -0.3 (slightly faster descent)
        # Target angle is 0 (upright)
        
        # Determine if we should fire main engine
        main_engine = 0
        
        # Early vertical braking
        if y > 0.3 and abs(vy) > 0.25:
            # Fire main engine when descending and far from ground
            if abs(vy) > 1.0:
                main_engine = 1
            elif abs(vy) > 0.7 and abs(x) < 0.15:
                main_engine = 1
        # Reduce thrust as we approach landing zone
        elif y <= 0.3 and abs(vy) > 0.7:
            main_engine = 1
        # Final approach - reduce thrust to control descent speed
        elif y <= 0.15 and abs(vy) > 0.5:
            main_engine = 1
        # Emergency braking when close to ground and moving too fast
        elif y <= 0.1 and abs(vy) > 0.35:
            main_engine = 1
            
        # Determine if we should fire side thrusters
        side_thrust = 0
        # Proportional control based on position and velocity
        if abs(x) > 0.05 and abs(vx) < 0.2:
            # Adjust thrust based on distance from target
            if x < -0.05:
                side_thrust = 1  # Fire left thruster
            elif x > 0.05:
                side_thrust = 2  # Fire right thruster
                
        # Additional angle correction with stronger threshold
        if abs(angle) > 0.12 and abs(angular_velocity) < 0.35:
            # Fire opposite side thruster to correct angle
            if angle > 0:
                side_thrust = 2  # Fire right thruster
            else:
                side_thrust = 1  # Fire left thruster
                
        # Fine-tune lateral control as we approach
        if y <= 0.35 and abs(x) > 0.08:
            if x < 0:
                side_thrust = 2  # Fire right thruster
            else:
                side_thrust = 1  # Fire left thruster
                
        # Reduce side thrust when close to landing zone to prevent overshoot
        if y <= 0.2 and abs(x) > 0.07:
            if abs(vx) > 0.25:
                # Cut side thrust to stabilize
                side_thrust = 0
            elif abs(x) > 0.1:
                # Apply gentle correction
                if x < 0:
                    side_thrust = 2  # Fire right thruster
                else:
                    side_thrust = 1  # Fire left thruster
                    
        # Ensure main engine is active when close to ground and descending
        if y <= 0.15 and abs(vy) > 0.2 and main_engine == 0:
            main_engine = 1
            
        # Apply gradual thrust reduction near ground
        if y <= 0.5 and abs(vy) > 0.2:
            main_engine = 1
            
        # Counter drift with opposite thrusters
        if y <= 0.3 and abs(x) > 0.1 and abs(vx) > 0.1:
            if x > 0:
                side_thrust = 1  # Fire left thruster to counter right drift
            else:
                side_thrust = 2  # Fire right thruster to counter left drift
                
        # Velocity-based stabilization
        if abs(vy) > 0.15 and y <= 0.3:
            main_engine = 1
            
        # Increase sensitivity for angle correction
        if abs(angle) > 0.08 and abs(angular_velocity) < 0.25:
            if angle > 0:
                side_thrust = 2  # Fire right thruster
            else:
                side_thrust = 1  # Fire left thruster
                
        # Apply more aggressive main engine when high velocity
        if y <= 0.2 and abs(vy) > 0.5:
            main_engine = 1
            
        # Fine-tune position control at low altitude
        if y <= 0.1 and abs(x) > 0.03:
            if x < 0:
                side_thrust = 2  # Fire right thruster
            else:
                side_thrust = 1  # Fire left thruster
                
        # Determine action based on conditions
        if main_engine == 1:
            action = 2  # Fire main engine
        elif side_thrust == 1:
            action = 1  # Fire left thruster
        elif side_thrust == 2:
            action = 3  # Fire right thruster
        else:
            action = 0  # Do nothing
            
        # Ensure action is within valid range
        action = max(0, min(3, action))
        
        return int(action)