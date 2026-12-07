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
        self.target_angular_velocity = 0.0
        
    def __call__(self, state):
        # Extract state components
        x = state[0]
        y = state[1]
        vx = state[2]
        vy = state[3]
        angle = state[4]
        angular_velocity = state[5]
        leg_left = state[6]
        leg_right = state[7]
        
        # Determine if we should fire main engine
        main_thrust = 0
        
        # Control descent with more aggressive early slowing
        if y < 0.9 and abs(vy) > 0.35:
            main_thrust = 1  # Fire main engine to slow descent
        elif y < 0.7 and abs(vy) > 0.25:
            main_thrust = 1  # Fire main engine to slow descent
        elif y < 0.5 and abs(vy) > 0.15:
            main_thrust = 1  # Fire main engine to slow descent
            
        # Landing logic with stricter conditions
        if leg_left and leg_right and abs(vy) < 0.06 and abs(vx) < 0.06:
            main_thrust = 0  # Stop main thrust when landed
            
        # Prevent bounce by reducing thrust before contact
        if y < 0.02 and abs(vy) > 0.06:
            main_thrust = 0
            
        # Reduce main thrust when close to ground to prevent overshoot
        if y < 0.1 and abs(vy) > 0.18:
            main_thrust = 0
            
        # Add vertical velocity feedback to prevent overspeeding
        if y < 0.3 and vy < -0.35:
            main_thrust = 1  # Fire main engine to slow down fast descent
            
        # Add upward thrust as we approach the landing zone
        if y < 0.2 and vy < -0.2:
            main_thrust = 1  # Fire main engine to slow descent
            
        # Determine side thrust with more precise control
        side_thrust = 0
        
        # Horizontal correction with proportional control
        if abs(x) > 0.06 and abs(vx) > 0.06:
            # Fire side thrusters based on position and velocity
            if x < 0 and vx > 0:
                side_thrust = 2  # Fire right engine to slow leftward motion
            elif x > 0 and vx < 0:
                side_thrust = 1  # Fire left engine to slow rightward motion
                
        # Adjust for angle with more gradual correction
        if abs(angle) > 0.12:
            if angle > 0:
                side_thrust = 1  # Fire left engine to rotate back
            else:
                side_thrust = 2  # Fire right engine to rotate back
                
        # Fire side thrusters earlier for better horizontal stabilization
        if abs(x) > 0.07 and abs(vx) > 0.07 and y < 0.5:
            if x < 0 and vx > 0:
                side_thrust = 2  # Fire right engine to slow leftward motion
            elif x > 0 and vx < 0:
                side_thrust = 1  # Fire left engine to slow rightward motion
                
        # Stop side thrusters when close to target
        if abs(x) < 0.015 and abs(vx) < 0.015 and y < 0.15:
            side_thrust = 0
            
        # Add more responsive angle control
        if abs(angle) > 0.14 and abs(angular_velocity) < 0.12:
            if angle > 0:
                side_thrust = 1  # Fire left engine to rotate back
            else:
                side_thrust = 2  # Fire right engine to rotate back
                
        # Increase sensitivity for final landing phase
        if y < 0.07 and abs(vy) < 0.07:
            main_thrust = 0  # Reduce main thrust in final phase
            
        # Gradual thrust reduction near ground to avoid overshoot
        if y < 0.11 and abs(vy) < 0.14 and abs(vx) < 0.07:
            main_thrust = 0  # Stop main thrust when near ground
            
        # Early angle correction to prevent late tilting
        if abs(angle) > 0.09 and y > 0.25:
            if angle > 0:
                side_thrust = 1  # Fire left engine to rotate back
            else:
                side_thrust = 2  # Fire right engine to rotate back
                
        # Target midpoint between flags (x=0) with smoother approach
        if abs(x) > 0.05 and abs(vx) > 0.05 and y < 0.35:
            if x < 0 and vx > 0:
                side_thrust = 2  # Fire right engine to slow leftward motion
            elif x > 0 and vx < 0:
                side_thrust = 1  # Fire left engine to slow rightward motion
                
        # Reduce side thrust near ground to prevent oscillation
        if y < 0.15 and abs(x) > 0.03:
            side_thrust = 0
            
        # Increase main thrust when descending rapidly and near ground
        if y < 0.2 and vy < -0.4 and abs(vx) < 0.1:
            main_thrust = 1
            
        # Reduce main thrust during final approach to avoid overshoot
        if y < 0.08 and abs(vy) < 0.08:
            main_thrust = 0
            
        # Final stabilization before landing
        if y < 0.05 and abs(vy) < 0.05:
            main_thrust = 0
            
        # Choose action based on thrust decisions
        action = 0  # No thrust
        if main_thrust == 1:
            action = 2  # Fire main engine
        elif side_thrust == 1:
            action = 3  # Fire left engine
        elif side_thrust == 2:
            action = 1  # Fire right engine
            
        return int(action)