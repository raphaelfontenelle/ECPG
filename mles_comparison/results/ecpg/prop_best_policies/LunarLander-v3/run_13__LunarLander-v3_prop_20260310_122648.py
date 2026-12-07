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
            'vertical_distance': 0.10,
            'horizontal_distance': 0.15,
            'vertical_velocity': 0.18,
            'horizontal_velocity': 0.05,
            'angle': 0.08
        }
        self.gains = {
            'kp_x': 3.5,
            'kd_x': 1.8,
            'kp_y': 4.0,
            'kd_y': 2.2,
            'kp_angle': 3.0,
            'kd_angle': 1.8
        }
        self.main_engine_active = False
        self.side_thruster_active = False
        self.side_thruster_start_time = 0
        self.max_side_thruster_duration = 0.30
        self.landing_zone_width = 0.30
        self.safe_altitude = 0.35
        self.safe_velocity = 0.18
        self.safe_angle = 0.08
        self.prev_state = None
        self.landed = False
        self.last_action = 0
        self.stable_count = 0
        self.land_approach = False
        self.land_threshold = 0.03
        self.max_landing_velocity = 0.10
        self.max_landing_angle = 0.06
        self.min_altitude_for_main = 0.22
        self.max_side_thruster_time = 0.22
        self.max_landing_altitude = 0.12
        self.min_landing_velocity = 0.04
        self.stabilize_threshold = 0.02
        self.land_approach_started = False
        self.final_descent = False
        self.max_altitude_for_side = 0.28
        self.min_altitude_for_main = 0.18
        self.max_vertical_velocity = 0.23
        self.max_horizontal_velocity = 0.08
        self.max_angle = 0.12
        self.stable_landing = False
        self.side_thruster_cooldown = 0
        self.side_thruster_cooldown_time = 0.18
        self.max_main_thrust_altitude = 0.28
        self.min_main_thrust_altitude = 0.13
        self.landing_altitude = 0.05
        self.landing_velocity = 0.08
        self.landing_angle = 0.05
        self.early_correction_altitude = 0.32
        self.early_correction_angle = 0.08
        self.stabilization_time = 0
        self.stabilization_threshold = 0.03
        
    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact = state
        
        # If legs are touching, we're done
        if leg1_contact or leg2_contact:
            self.landed = True
            return 0  # Stop all engines
        
        # Initialize action
        action = 0
        
        # Determine if we should fire main engine
        main_engine = 0
        if y < self.min_main_thrust_altitude and abs(vy) > self.landing_velocity:
            main_engine = 1
        
        # Determine if we should fire side thrusters
        side_thrust = 0
        
        # Use proportional control for angle
        angle_control = 0
        if abs(angle) > self.max_angle:
            if angle > 0:
                angle_control = 3  # Fire left side thruster to reduce angle
            else:
                angle_control = 2  # Fire right side thruster to reduce angle
        
        # Early correction for vertical oscillations
        if y < self.early_correction_altitude and abs(vy) > self.max_vertical_velocity * 0.7:
            if abs(x) > self.stabilize_threshold:
                if x > 0:
                    side_thrust = 3  # Fire left side thruster
                else:
                    side_thrust = 2  # Fire right side thruster
        
        # Use side thrusters to dampen oscillations
        if self.side_thruster_cooldown <= 0:
            if abs(vy) > self.max_vertical_velocity * 0.8 and abs(angle) > self.early_correction_angle:
                if abs(x) > self.stabilize_threshold:
                    if x > 0:
                        side_thrust = 3  # Fire left side thruster
                    else:
                        side_thrust = 2  # Fire right side thruster
            elif abs(y) < self.landing_altitude and abs(vy) > self.landing_velocity:
                if abs(x) > self.stabilize_threshold:
                    if x > 0:
                        side_thrust = 3  # Fire left side thruster
                    else:
                        side_thrust = 2  # Fire right side thruster
            elif abs(y) < self.landing_altitude and abs(vy) < self.landing_velocity:
                if abs(angle) > self.landing_angle:
                    if angle > 0:
                        side_thrust = 3  # Fire left side thruster
                    else:
                        side_thrust = 2  # Fire right side thruster
        
        # Apply side thruster control
        if side_thrust != 0:
            # Limit side thruster duration
            if not self.side_thruster_active:
                self.side_thruster_active = True
                self.side_thruster_start_time = 0
            else:
                self.side_thruster_start_time += 1
                if self.side_thruster_start_time > self.max_side_thruster_time:
                    side_thrust = 0
                    self.side_thruster_active = False
        else:
            self.side_thruster_active = False
        
        # Choose action based on conditions
        if main_engine == 1 and abs(vy) > 0.20:
            action = 1  # Fire main engine
        elif side_thrust != 0:
            action = side_thrust  # Fire side thruster
        elif angle_control != 0:
            action = angle_control  # Fire side thruster to correct angle
        else:
            action = 0  # Do nothing
        
        # If close to ground and almost stopped, fire main engine to slow down
        if y < 0.05 and abs(vy) < 0.10 and abs(vx) < 0.09 and abs(angle) < 0.04:
            action = 1  # Fire main engine to land softly
        
        # Reduce main engine thrust during final approach
        if y < 0.07 and abs(vy) < 0.11:
            action = 1  # Fire main engine with reduced thrust
            
        # Fine-tune control for stable landing
        if y < 0.04 and abs(vy) < 0.04 and abs(vx) < 0.04:
            if abs(angle) < 0.015:
                self.stable_count += 1
                if self.stable_count > 4:
                    action = 0  # Stop all engines
            else:
                if angle > 0:
                    action = 3  # Fire left side thruster to stabilize
                else:
                    action = 2  # Fire right side thruster to stabilize
                    
        # Ensure main engine is only used when needed
        if y > 0.25 and abs(vy) < 0.10 and abs(vx) < 0.09:
            action = 0  # Stop main engine
            
        # Prevent oscillation by limiting side thruster use near ground
        if y < 0.12 and abs(x) > 0.08:
            action = 0  # Disable side thrusters when close to ground
            
        # Ensure we don't overuse side thrusters
        if abs(x) < 0.04 and abs(vx) < 0.04:
            # Stabilize horizontal position
            if x > 0.015:
                action = 3  # Fire left side thruster
            elif x < -0.015:
                action = 2  # Fire right side thruster
            else:
                action = 0  # Stop side thrusters
                
        # Prevent oscillation during final descent
        if y < 0.09 and abs(vy) < 0.09 and abs(x) > 0.04:
            if x > 0:
                action = 3  # Fire left side thruster to correct position
            else:
                action = 2  # Fire right side thruster to correct position
                
        # If we're in a stable state, reduce engine power
        if self.last_action == 1 and abs(vy) < 0.10 and y < 0.09:
            action = 1  # Maintain gentle thrust
            
        # Land approach detection
        if y < 0.09 and abs(vy) < 0.17 and abs(vx) < 0.09:
            self.land_approach = True
            
        # Final approach control
        if self.land_approach:
            if abs(angle) > self.max_landing_angle:
                if angle > 0:
                    action = 3  # Fire left side thruster to stabilize
                else:
                    action = 2  # Fire right side thruster to stabilize
            elif abs(vy) > self.max_landing_velocity:
                action = 1  # Fire main engine for landing
            elif abs(vy) < self.max_landing_velocity and abs(vx) < 0.04:
                action = 0  # Stop all engines
            else:
                action = 0  # Stop all engines
                
        # Prevent oscillation during final approach
        if y < 0.04 and abs(vy) < 0.09 and abs(x) > 0.03:
            if x > 0:
                action = 3  # Fire left side thruster to correct position
            else:
                action = 2  # Fire right side thruster to correct position
                
        # Reduce main engine thrust when close to ground to prevent overshooting
        if y < 0.09 and abs(vy) > 0.12:
            action = 1  # Reduce main engine thrust
            
        # Stabilize horizontal position during final approach
        if y < 0.09 and abs(x) > self.stabilize_threshold:
            if x > 0:
                action = 3  # Fire left side thruster to correct position
            else:
                action = 2  # Fire right side thruster to correct position
                
        # Emergency stop if too close to ground
        if y < 0.015 and abs(vy) > 0.10:
            action = 0  # Stop all engines
            
        # Early thrust reduction
        if y < 0.14 and abs(vy) > 0.22:
            action = 1  # Fire main engine to slow down
            
        # Horizontal stabilization
        if y < 0.30 and abs(x) > 0.10:
            if x > 0:
                action = 3  # Fire left side thruster
            else:
                action = 2  # Fire right side thruster
                
        # Final precision burn
        if y < 0.05 and abs(vy) < 0.11:
            action = 1  # Fire main engine for gentle landing
            
        # Prevent hard landings
        if y < 0.018 and abs(vy) > 0.14:
            action = 0  # Stop all engines
            
        # Stabilize angle during final approach
        if y < 0.08 and abs(angle) > 0.05:
            if angle > 0:
                action = 3  # Fire left side thruster
            else:
                action = 2  # Fire right side thruster
                
        # Avoid oscillation near ground
        if y < 0.03 and abs(x) > 0.03:
            action = 0  # Stop side thrusters
            
        # Side thruster cooldown
        if self.side_thruster_cooldown > 0:
            self.side_thruster_cooldown -= 1
            
        if side_thrust != 0:
            self.side_thruster_cooldown = self.side_thruster_cooldown_time
            
        self.last_action = action
        return int(action)