import numpy as np
from collections import deque
import random

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.state_history = deque(maxlen=10)
        self.control_mode = 'approach'
        self.landing_sequence = deque(maxlen=5)
        self.fuel_efficiency = 0.0
        self.target_x = 0.0
        self.target_y = 0.0
        self.target_vx = 0.0
        self.target_vy = 0.0
        self.target_angle = 0.0
        self.adaptive_threshold = 0.6
        self.landing_zone = [-0.2, 0.2]
        self.state_machine = {
            'approach': 0,
            'rotate': 1,
            'brake': 2,
            'hover': 3,
            'emergency': 4
        }
        self.last_action = 0
        self.emergency_count = 0
        self.trajectory_prediction = np.zeros(5)
        self.angle_kp = 1.5
        self.angle_kd = 0.3
        self.position_kp = 1.2
        self.position_kd = 0.25
        self.velocity_kp = 1.0
        self.velocity_kd = 0.2
        self.stabilization_threshold = 0.1
        self.emergency_angle_threshold = 0.4
        self.emergency_velocity_threshold = 0.7
        self.landing_velocity_threshold = 0.07
        self.landing_angle_threshold = 0.02
        self.landing_x_threshold = 0.01
        self.deadband = 0.01
        self.thrust_reduction_factor = 0.8
        self.max_thrust = 0.9
        self.min_thrust = 0.1
        self.landing_zone_width = 0.3
        self.landing_altitude_threshold = 0.07
        self.stable_approach_altitude = 0.3
        self.stable_approach_velocity = 0.2
        self.early_brake_altitude = 0.5
        self.early_brake_velocity = 0.3
        self.stabilize_angle_threshold = 0.06
        self.stabilize_velocity_threshold = 0.06
        self.landing_brake_altitude = 0.2
        self.landing_brake_velocity = 0.12
        self.max_horizontal_correction = 0.12
        self.min_vertical_velocity = -0.25
        self.max_vertical_velocity = -0.03
        self.terminal_velocity = 0.1
        self.landing_zone_center = 0.0
        self.landing_zone_tolerance = 0.03
        self.angle_tolerance = 0.025
        self.velocity_tolerance = 0.05
        self.position_tolerance = 0.03
        self.landing_zone_size = 0.3
        self.early_brake_factor = 0.7
        self.brake_threshold = 0.15
        self.emergency_brake = 0.12
        self.stable_approach_factor = 0.8
        self.landing_stabilization_factor = 0.6
        self.stabilize_counter = 0
        self.stabilize_threshold = 0.05
        
    def predict_landing(self, state):
        x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact = state
        predicted_y = y + vy * 0.15
        predicted_x = x + vx * 0.15
        return predicted_x, predicted_y
        
    def adaptive_thresholding(self, state):
        x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact = state
        base_threshold = 0.25
        altitude_factor = max(0.1, min(1.0, y / 0.9))
        speed_factor = max(0.1, min(1.0, abs(vy) / 1.8))
        return base_threshold * altitude_factor * speed_factor
        
    def get_control_action(self, state):
        x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact = state
        
        # Emergency handling
        if abs(vy) > self.emergency_velocity_threshold or abs(angle) > self.emergency_angle_threshold:
            self.emergency_count += 1
            if self.emergency_count > 3:
                self.control_mode = 'emergency'
        else:
            self.emergency_count = 0
            
        if self.control_mode == 'emergency':
            if abs(angle) > 0.14:
                return 2 if angle > 0 else 1
            elif abs(vy) > 0.35:
                return 3
            else:
                return 0
                
        # Landing mode
        if leg1_contact or leg2_contact:
            self.control_mode = 'land'
            return 0
            
        # Check if we're in landing zone
        in_landing_zone = (abs(x) < 0.2) and (abs(y) < 0.1)
        if in_landing_zone and abs(vy) < self.landing_velocity_threshold and abs(angle) < self.landing_angle_threshold:
            # Soft landing
            if abs(vy) < 0.045 and abs(angle) < 0.018:
                return 0  # Stop all engines
            else:
                # Reduce thrust gradually
                if abs(vy) > 0.065:
                    return 3 if abs(vy) > 0.12 else 0
                else:
                    return 0
        elif abs(y) < 0.4 and abs(vy) < 0.3 and abs(angle) < 0.2:
            # Stabilize approach
            if abs(angle) > 0.075:
                return 2 if angle > 0 else 1
            elif abs(x) > 0.035:
                return 1 if x < 0 else 2
            else:
                return 3
        else:
            # Normal descent
            # Proportional control based on distance to target
            target_y = 0.0
            target_x = 0.0
            target_angle = 0.0
            
            # Calculate thrust needed for vertical descent
            desired_vy = -0.15  # Target vertical velocity
            vy_error = desired_vy - vy
            thrust_control = self.velocity_kp * vy_error
            
            # Adjust for angle
            angle_error = target_angle - angle
            angle_control = self.angle_kp * angle_error
            
            # Combine control signals
            combined_control = thrust_control + angle_control
            
            # Limit thrust
            combined_control = np.clip(combined_control, -1.0, 1.0)
            
            # Determine action based on combined control
            if combined_control > 0.1:
                # Fire main engine
                action = 2
            elif combined_control < -0.1:
                # Fire side thrusters
                action = 1 if combined_control < -0.5 else 3
            else:
                # Do nothing or minimal control
                action = 0
                
            # Apply horizontal correction if needed
            if abs(x) > 0.045:
                if x < 0:
                    action = 1  # Fire left engine
                else:
                    action = 3  # Fire right engine
                    
            # Reduce thrust near landing to prevent oscillation
            if y < 0.21 and abs(vy) > 0.1:
                action = 0 if action == 2 else action
                
            # Additional stabilization logic
            if abs(angle) > self.stabilize_angle_threshold and abs(vy) < self.stabilize_velocity_threshold:
                # Apply corrective thrust to stabilize angle
                if angle > 0:
                    action = 1  # Fire left engine to counter angle
                else:
                    action = 3  # Fire right engine to counter angle
                    
            # Reduce main engine thrust before landing
            if y < self.landing_brake_altitude and abs(vy) > self.landing_brake_velocity:
                action = 0 if action == 2 else action
                
            # Early brake logic
            if y < self.early_brake_altitude and abs(vy) > self.early_brake_velocity:
                # Reduce thrust to avoid overshooting
                if action == 2:
                    action = 0
                    
            # Prevent excessive horizontal movement
            if abs(x) > 0.075 and abs(vx) > 0.035:
                if x < 0:
                    action = 1  # Fire left engine to correct position
                else:
                    action = 3  # Fire right engine to correct position
                    
            # Stabilization logic for pitch
            if abs(angle) > self.stabilize_threshold:
                self.stabilize_counter += 1
                if self.stabilize_counter > 2:
                    if angle > 0:
                        action = 1  # Fire left engine to stabilize
                    else:
                        action = 3  # Fire right engine to stabilize
            else:
                self.stabilize_counter = 0
                
            # Reduce main thrust when close to ground to avoid oscillation
            if y < 0.15 and abs(vy) > 0.08:
                action = 0 if action == 2 else action
                
            # Reduce thrust when approaching landing zone to prevent overshoot
            if abs(x) < 0.1 and abs(vy) > 0.1:
                action = 0 if action == 2 else action
                
            return action
                
        return 0
        
    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact = state
        
        self.state_history.append(state)
        self.adaptive_threshold = self.adaptive_thresholding(state)
        
        pred_x, pred_y = self.predict_landing(state)
        
        # Use the improved control logic
        action = self.get_control_action(state)
        
        # Add some randomness for exploration
        if random.random() < 0.02:
            action = random.choice([0, 1, 2, 3])
            
        return action