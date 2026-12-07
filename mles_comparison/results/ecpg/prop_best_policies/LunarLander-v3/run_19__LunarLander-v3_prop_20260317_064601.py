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
        # Extract state components
        x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact = state
        
        # Initialize thrust decisions
        main_thrust = 0
        side_thrust = 0
        
        # Proportional control for vertical velocity
        if y > 0.1:
            # Fire main engine if descending too fast
            if vy < -1.0:
                main_thrust = 1
            elif vy < -0.8:
                # Reduce main thrust to control descent rate
                main_thrust = 1 if np.random.rand() > 0.6 else 0
            else:
                # Minimal thrust for fine control
                main_thrust = 0
        
        # Horizontal stabilization
        if abs(x) > 0.05:
            if x > 0:
                side_thrust = 3  # Fire right engine
            else:
                side_thrust = 2  # Fire left engine
        else:
            # Reduce side thrust if close to center
            side_thrust = 0
        
        # Angle stabilization
        if abs(angle) > 0.06:
            if angle > 0:
                side_thrust = 3
            else:
                side_thrust = 2
        else:
            # Stop side thrust if upright
            side_thrust = 0
        
        # Prevent oscillation and maintain stability
        if abs(angular_velocity) > 0.3 and abs(angle) > 0.06:
            if angular_velocity > 0:
                side_thrust = 3
            else:
                side_thrust = 2
        
        # Landing phase
        if y < 0.1 and abs(vy) < 0.02:
            # Try to land gently
            if abs(x) < 0.03 and abs(vx) < 0.03:
                main_thrust = 0  # Stop main thrust when landed
            else:
                # Apply gentle thrust to stabilize
                if abs(vy) > 0.01:
                    main_thrust = 1 if np.random.rand() > 0.4 else 0
        
        # Prioritize soft landing
        if y < 0.02 and abs(vy) < 0.015:
            main_thrust = 0
        
        # Avoid excessive speed
        if abs(vx) > 0.12 or abs(vy) > 0.3:
            # Reduce thrust to control speed
            main_thrust = 0 if np.random.rand() > 0.8 else main_thrust
        
        # Limit right thruster use after frame 4 to prevent overshooting
        if x > 0.35 and side_thrust == 3:
            side_thrust = 0  # Stop right thrust to prevent overshooting
        
        # Prioritize vertical control during descent
        if y < 0.25 and vy < -0.1:
            main_thrust = 1  # Ensure main thrust during descent
            
        # Early descent control
        if y < 0.6 and vy < -0.18:
            main_thrust = 1
            
        # Proactive horizontal correction
        if x < -0.07 and abs(vx) < 0.07:
            side_thrust = 3  # Fire right thruster to correct left drift
        elif x > 0.07 and abs(vx) < 0.07:
            side_thrust = 2  # Fire left thruster to correct right drift
            
        # Choose action based on conditions
        if main_thrust == 1:
            action = 2  # Fire main engine
        elif side_thrust == 2:
            action = 1  # Fire left side thruster
        elif side_thrust == 3:
            action = 3  # Fire right side thruster
        else:
            action = 0  # Do nothing
            
        # Ensure action is within valid range
        action = max(0, min(3, action))
        
        return int(action)