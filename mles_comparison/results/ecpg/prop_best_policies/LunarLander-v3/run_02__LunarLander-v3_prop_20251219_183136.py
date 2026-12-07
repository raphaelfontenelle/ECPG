import numpy as np
from collections import deque
import random

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.state_history = deque(maxlen=10)
        self.action_history = deque(maxlen=10)
        self.phase = "search"
        self.target_x = 0.0
        self.target_y = 0.0
        self.target_vx = 0.0
        self.target_vy = 0.0
        self.target_angle = 0.0
        self.landing_pad_width = 0.2
        self.landing_pad_x = 0.0
        self.landing_pad_y = 0.0
        self.landing_detected = False
        self.landing_start_time = 0
        self.landing_count = 0
        self.adaptive_factor = 1.0
        self.predictive_model = {"vx": 0.0, "vy": 0.0, "angle": 0.0}
        self.emergency_mode = False
        self.emergency_timer = 0
        self.stabilization_counter = 0
        self.trajectory_prediction = []
        self.search_counter = 0
        self.thrust_reduction_factor = 1.0
        self.landing_phase = False
        self.landing_start_y = 0.0
        self.max_landing_velocity = 0.5
        self.min_landing_velocity = 0.05
        self.stable_landing = False
        
    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact = state
        
        # Update state history
        self.state_history.append(state)
        
        # Emergency detection
        if abs(vy) > 1.0 or abs(angle) > 0.5 or y < 0.1:
            self.emergency_mode = True
            self.emergency_timer = 30
        elif self.emergency_timer > 0:
            self.emergency_timer -= 1
            if self.emergency_timer == 0:
                self.emergency_mode = False
                
        # Phase transitions
        if self.phase == "search":
            if y < 1.5 and vy > 0.1:
                self.phase = "approach"
                self.landing_start_time = len(self.state_history)
                
        elif self.phase == "approach":
            if y < 0.3:
                self.phase = "land"
                
        # Predictive trajectory
        if len(self.state_history) >= 5:
            self.predict_trajectory()
            
        # Emergency handling
        if self.emergency_mode:
            return self.emergency_control(state)
            
        # Adaptive control based on recent performance
        self.update_adaptive_factor()
        
        # Landing control
        if self.phase == "land":
            return self.landing_control(state)
            
        # Approach control
        elif self.phase == "approach":
            return self.approach_control(state)
            
        # Search control
        else:
            return self.search_control(state)
            
    def emergency_control(self, state):
        x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact = state
        action = 0
        
        # Try to stabilize first
        if abs(angle) > 0.2:
            if angle > 0:
                action = 3  # Right thrust
            else:
                action = 1  # Left thrust
        elif abs(vy) > 0.5:
            action = 2  # Main thrust
        else:
            action = 0
            
        return action
        
    def landing_control(self, state):
        x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact = state
        
        # Calculate target velocities based on predictive model
        target_vy = -0.12 * self.adaptive_factor
        target_vx = -vx * 0.1
        
        # Angle control
        target_angle = 0.0
        angle_error = target_angle - angle
        
        # Landing stabilization
        if leg1_contact or leg2_contact:
            self.stabilization_counter += 1
            if self.stabilization_counter > 3:
                target_vy = -0.05
                target_vx = 0.0
        else:
            self.stabilization_counter = 0
            
        # Control logic
        action = 0
        
        # Main thrust control - reduce thrust as we approach landing
        if abs(vy - target_vy) > 0.06 and y > 0.1:
            if vy < target_vy:
                # Reduce thrust to prevent oscillation
                thrust_reduction = min(1.0, max(0.1, 1.0 - (y - 0.1) / 0.5))
                if thrust_reduction < 0.5:
                    action = 2  # Fire main engine
                elif thrust_reduction < 0.8:
                    action = 0  # Reduce thrust
                else:
                    action = 0  # Minimal thrust
            elif vy > target_vy:
                action = 0  # No main thrust
                
        # Side thrust for position control
        if abs(x) > 0.02 and abs(vy) < 0.2:
            if x > 0:
                action = 1  # Left thrust
            else:
                action = 3  # Right thrust
                
        # Angle correction
        if abs(angle_error) > 0.06 and abs(vy) < 0.1:
            if angle_error > 0:
                action = 1  # Left thrust
            else:
                action = 3  # Right thrust
                
        # Final safety check
        if abs(angle) > 0.25:
            if angle > 0:
                action = 3  # Correct angle
            else:
                action = 1  # Correct angle
                
        # Limit vertical velocity to prevent oscillation
        if abs(vy) > self.max_landing_velocity:
            if vy < 0:
                action = 2  # Fire main engine to slow down
            else:
                action = 0  # No main thrust
                
        return action
        
    def approach_control(self, state):
        x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact = state
        
        # Target approach position
        target_x = 0.0
        target_y = 0.7
        
        # Control based on distance to target
        x_error = target_x - x
        y_error = target_y - y
        
        action = 0
        
        # Horizontal position control
        if abs(x_error) > 0.06:
            if x_error > 0:
                action = 3  # Right thrust
            else:
                action = 1  # Left thrust
                
        # Vertical control
        elif abs(y_error) > 0.06:
            if y_error > 0:
                action = 2  # Main thrust
            else:
                action = 0  # No thrust
                
        # Angle control
        if abs(angle) > 0.06:
            if angle > 0:
                action = 1  # Left thrust
            else:
                action = 3  # Right thrust
                
        return action
        
    def search_control(self, state):
        x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact = state
        
        # Random exploration in early phase
        if random.random() < 0.1:
            return random.randint(0, 3)
            
        # Simple proportional control to center
        target_x = 0.0
        x_error = target_x - x
        
        action = 0
        if abs(x_error) > 0.06:
            if x_error > 0:
                action = 3  # Right thrust
            else:
                action = 1  # Left thrust
                
        return action
        
    def predict_trajectory(self):
        if len(self.state_history) < 5:
            return
            
        # Simple linear prediction
        recent_states = list(self.state_history)[-5:]
        x_values = [s[0] for s in recent_states]
        y_values = [s[1] for s in recent_states]
        vx_values = [s[2] for s in recent_states]
        vy_values = [s[3] for s in recent_states]
        
        # Simple average prediction
        self.predictive_model["vx"] = np.mean(vx_values)
        self.predictive_model["vy"] = np.mean(vy_values)
        self.predictive_model["angle"] = np.mean([s[4] for s in recent_states])
        
    def update_adaptive_factor(self):
        # Adjust based on recent performance
        if len(self.state_history) < 10:
            self.adaptive_factor = 1.0
            return
            
        recent_states = list(self.state_history)[-10:]
        y_positions = [s[1] for s in recent_states]
        vy_positions = [s[3] for s in recent_states]
        
        # Adaptive factor based on descent rate
        avg_vy = np.mean(vy_positions)
        if avg_vy < -0.35:
            self.adaptive_factor = 0.6
        elif avg_vy > -0.12:
            self.adaptive_factor = 1.2
        else:
            self.adaptive_factor = 1.0