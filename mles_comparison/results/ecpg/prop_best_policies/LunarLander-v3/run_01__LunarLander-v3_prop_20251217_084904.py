import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.prev_angle = 0
        self.prev_vy = 0
        self.landed = False
        self.target_x = 0.0
        self.target_y = 0.05
        self.landing_speed_threshold = 0.08
        self.landing_angle_threshold = 0.04
        self.vertical_speed_threshold = 0.02
        self.rotation_threshold = 0.04
        self.horizontal_speed_threshold = 0.03
        self.max_horizontal_adjust = 0.3
        self.min_vertical_distance = 0.1
        self.thrust_reduction_factor = 0.6
        self.landing_zone_width = 0.3
        self.stabilization_threshold = 0.02
        self.prev_y = 0
        self.prev_vx = 0
        self.prev_vy = 0
        self.prev_angle = 0
        self.landing_phase = False
        self.emergency_brake = False
        
    def __call__(self, state):
        # Extract state components
        x, y, vx, vy, angle, angular_velocity, leg_left, leg_right = state
        
        # If both legs are touching, stop all engines
        if leg_left == 1 and leg_right == 1:
            self.landed = True
            return 0
            
        # If landed, do nothing
        if self.landed:
            return 0
            
        action = 0  # Default: do nothing
        
        # Stabilize rotation early
        if abs(angle) > self.rotation_threshold:
            if angle > 0:
                action = 3  # Fire right engine to rotate counter-clockwise
            else:
                action = 1  # Fire left engine to rotate clockwise
            return int(action)
            
        # Emergency stabilization if angular velocity is high
        if abs(angular_velocity) > 0.5:
            if angular_velocity > 0:
                action = 1  # Fire right engine
            else:
                action = 2  # Fire left engine
            return int(action)
            
        # Early descent control
        if y > 0.5 and abs(vy) > 0.3:
            action = 0  # Do nothing to allow descent
            return int(action)
            
        # Control descent rate
        if y > 0.2 and abs(vy) > 0.1:
            action = 0  # Do nothing to allow controlled descent
            return int(action)
            
        # Fine-tune horizontal position near ground
        if y < 0.15 and abs(x) > 0.03:
            if x > 0:
                action = 1  # Fire right engine
            else:
                action = 2  # Fire left engine
            return int(action)
            
        # Adjust horizontal velocity to prevent oscillations
        if abs(vx) > self.horizontal_speed_threshold:
            if vx > 0:
                action = 1  # Fire right engine to slow down
            else:
                action = 2  # Fire left engine to slow down
            return int(action)
            
        # Prevent oscillations around center
        if abs(x) < 0.01 and abs(vx) < 0.01:
            action = 0  # Do nothing
            return int(action)
            
        # Reduce vertical speed only when close to ground
        if y < 0.3 and abs(vy) > self.vertical_speed_threshold:
            action = 3  # Fire main engine to slow down
            return int(action)
            
        # Fine-tune landing near ground
        if y < 0.1 and abs(vy) < 0.01:
            action = 3  # Fire main engine to land softly
            return int(action)
            
        # Soft landing when close to ground and slow descent
        if y < 0.1 and abs(vy) < 0.03:
            action = 3  # Fire main engine to land softly
            return int(action)
            
        # Maintain thrust for soft landing
        if y < 0.2 and abs(vy) < 0.02:
            action = 3  # Fire main engine to land softly
            return int(action)
            
        # Control horizontal position with more precision
        if abs(x) > 0.1:
            if x > 0:
                action = 1  # Fire right engine
            else:
                action = 2  # Fire left engine
            return int(action)
            
        # Emergency brake if needed
        if self.emergency_brake:
            action = 3  # Fire main engine to stop
            return int(action)
            
        # If we're in landing phase and close to ground, stabilize
        if y < 0.15 and abs(vy) < 0.01:
            if abs(vx) < 0.005 and abs(x) < 0.005:
                action = 3  # Fire main engine to land softly
                return int(action)
                
        # If we're close to ground but still moving fast, slow down
        if y < 0.1 and abs(vy) > 0.02:
            action = 3  # Fire main engine to slow down
            return int(action)
            
        return int(action)