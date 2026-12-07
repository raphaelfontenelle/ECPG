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
        self.prev_vx = 0.0
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.prev_action = 0
        self.thrust_timer = 0
        self.max_thrust_time = 0.2
        self.landing_zone_width = 0.25  # Width of landing zone
        self.landing_zone_center = 0.0
        self.land_safe_vy = -0.02
        self.land_safe_vx = 0.02
        self.land_safe_angle = 0.02
        self.land_threshold = 0.12
        
    def __call__(self, state):
        # Extract state components
        x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact = state
        
        # Initialize action
        action = 0
        
        # Target landing parameters
        target_y = 0.0
        target_vy = self.land_safe_vy
        target_angle = 0.0
        target_vx = 0.0
        
        # Control parameters
        Kp_angle = 12.0
        Kp_vy = 6.0
        Kp_vx = 4.0
        Kp_x = 5.0
        
        # Compute control signals
        angle_error = target_angle - angle
        vy_error = target_vy - vy
        vx_error = target_vx - vx
        x_error = self.target_x - x
        
        # Determine if we are close to the ground
        close_to_ground = y < self.land_threshold
        
        # Determine if we are in landing zone
        in_landing_zone = abs(x) < self.landing_zone_width / 2
        
        # Angle control (rotate to upright)
        if abs(angle_error) > 0.02:
            if angle_error > 0:
                action = 1  # Fire right thruster
            else:
                action = 2  # Fire left thruster
        # Vertical velocity control
        elif abs(vy_error) > 0.03 and not close_to_ground:
            action = 3  # Fire main engine
        # Vertical position control when close to ground
        elif close_to_ground and abs(vy) > 0.08:
            action = 3  # Fire main engine
        # Horizontal velocity control
        elif abs(vx_error) > 0.03 and abs(vy) < 0.12:
            if vx_error > 0:
                action = 2  # Fire left thruster
            else:
                action = 1  # Fire right thruster
        # Horizontal position control
        elif abs(x_error) > 0.008 and abs(vy) < 0.12:
            if x_error > 0:
                action = 2  # Fire left thruster
            else:
                action = 1  # Fire right thruster
        # Fine-tune approach when close to ground
        elif close_to_ground and abs(vy) < 0.08:
            action = 3  # Fire main engine for final descent
        # Stabilize angle near ground
        elif close_to_ground and abs(angle) > 0.05:
            if angle > 0:
                action = 1  # Fire right thruster
            else:
                action = 2  # Fire left thruster
        # Final stabilization before touchdown
        elif close_to_ground and abs(vy) < 0.03 and abs(angle) < 0.03:
            action = 0  # Stop all engines
        else:
            action = 0  # Do nothing
            
        # Ensure action is within valid range
        action = max(0, min(3, action))
        
        # Prevent oscillation by limiting thruster usage
        if abs(vy) > 0.12 and abs(angle) > 0.08 and action in [1, 2]:
            action = 0  # Turn off side thrusters when too fast
            
        # Throttle down main engine to prevent altitude spikes
        if action == 3 and close_to_ground and abs(vy) > 0.05:
            action = 3  # Continue firing main engine
            
        # Limit continuous thrust time
        if action in [1, 2, 3]:
            self.thrust_timer += 1
            if self.thrust_timer > 10:  # About 0.2 seconds at 50fps
                action = 0
                self.thrust_timer = 0
        else:
            self.thrust_timer = 0
            
        # Ensure action is within valid range
        action = max(0, min(3, action))
        
        # Additional safety checks for landing
        if close_to_ground and abs(x) > self.landing_zone_width / 2:
            # If we're too far from the center, use corrective thrusters
            if x > 0:
                action = 1  # Fire right thruster
            else:
                action = 2  # Fire left thruster
                
        # Prevent excessive side thruster use near landing
        if close_to_ground and action in [1, 2] and abs(vy) < 0.05:
            action = 0  # Stop side thrusters if already near landing
            
        # Prevent overuse of main engine near ground
        if close_to_ground and action == 3 and abs(vy) < 0.03:
            action = 0  # Stop main engine if already nearly stopped
            
        return int(action)