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
        self.max_thrust = 1.0
        self.max_side_thrust = 1.0
        self.prev_angle = 0.0
        self.prev_vy = 0.0
        self.landing_phase = False
        self.stabilizing = False
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.prev_vx = 0.0
        self.prev_vy = 0.0
        self.prev_angle = 0.0
        self.prev_action = 0
        self.landed = False
        self.tolerance = 0.05
        self.land_threshold = 0.05
        self.stable_threshold = 0.01
        self.landing_speed = 0.1
        self.angle_threshold = 0.1
        self.max_lateral_speed = 0.2
        self.min_altitude = 0.05
        self.descent_rate = -0.8
        self.stabilize_gain = 1.5
        self.thrust_threshold = 0.05
        self.angle_gain = 2.0
        self.position_gain = 1.0
        self.velocity_gain = 0.5
        
    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact = state
        
        # Initialize action
        action = 0
        
        # Check if landed
        if leg1_contact and leg2_contact:
            self.landed = True
            return 0
        
        # Landing phase detection
        if y < 0.2 and abs(vy) < 0.3:
            self.landing_phase = True
            
        # PID-like control for vertical velocity
        target_vy = self.descent_rate * (y - 0.1)  # Slightly faster descent rate
        target_vy = np.clip(target_vy, -2.0, 0.0)  # Wider cap on target vertical velocity
        vy_error = target_vy - vy
        
        # PID-like control for horizontal position
        target_x = 0.0
        x_error = target_x - x
        vx_error = -vx  # Counteract horizontal velocity
        
        # PID-like control for angle
        target_angle = 0.0
        angle_error = target_angle - angle
        
        # Determine main engine thrust with more controlled logic
        main_thrust = 0
        if y > 0.3:  # Fire earlier when higher
            if abs(vy) > 0.7:  # Fire main engine more aggressively when falling fast
                main_thrust = 1
            elif abs(vy) < 0.15 and abs(angle) > 0.15:  # Stabilize more aggressively
                main_thrust = 1
        elif y <= 0.3:  # Start landing phase earlier
            if abs(vy) > 0.2:  # Fire main engine earlier when still falling
                main_thrust = 1
            elif abs(vy) < 0.05 and abs(angle) > 0.05:  # Stabilize more aggressively near landing
                main_thrust = 1
        
        # Determine if we should fire side thrusters
        side_thrust = 0
        if abs(angle) > 0.08:  # Fire side thrusters earlier for rotation
            if angle > 0:
                side_thrust = 1
            else:
                side_thrust = 2
        elif abs(x) > 0.04:  # Fire side thrusters earlier for horizontal correction
            if x > 0:
                side_thrust = 2
            else:
                side_thrust = 1
        
        # Choose action based on what we need to do
        if main_thrust == 1:
            action = 2  # Fire main engine
        elif side_thrust == 1:
            action = 3  # Fire left side thruster
        elif side_thrust == 2:
            action = 1  # Fire right side thruster
        elif abs(vy) < 0.003 and abs(angle) < 0.0003 and abs(x) < 0.0003 and y < 0.003:
            # We're close to landing and stable, so we can land
            action = 0  # No thrust
        
        # Ensure we don't overshoot
        if abs(vy) < 0.003 and abs(angle) < 0.0003 and abs(x) < 0.0003 and y < 0.003:
            # We're close to landing and stable, so we can land
            action = 0  # No thrust
        
        # Add some hysteresis to avoid oscillation
        if abs(vy) < 0.001 and abs(angle) < 0.0001 and abs(x) < 0.0001 and y < 0.001:
            # We're very close to landing and stable, so we can land
            action = 0  # No thrust
            
        # Avoid excessive thrust in final stages
        if y < 0.03 and abs(vy) < 0.03:
            if main_thrust == 1:
                action = 0  # Stop main thrust when close to ground
                
        # Special handling for final approach
        if y < self.min_altitude:
            # Reduce thrust to prevent overshooting
            if abs(vy) > self.landing_speed:
                action = 2  # Fire main engine to slow descent
            else:
                # Stabilize orientation
                if abs(angle) > self.angle_threshold:
                    if angle > 0:
                        action = 3  # Fire left side thruster
                    else:
                        action = 1  # Fire right side thruster
                else:
                    # Maintain position
                    if abs(x) > 0.01:
                        if x > 0:
                            action = 1  # Fire right side thruster
                        else:
                            action = 3  # Fire left side thruster
                    else:
                        action = 0  # No thrust
                        
        return int(action)