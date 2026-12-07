import numpy as np
from collections import deque
import random

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.state_history = deque(maxlen=10)
        self.action_history = deque(maxlen=10)
        self.landing_zone = (0.0, 0.0)
        self.landing_target = (0.0, 0.0)
        self.flight_phase = "initial"
        self.landed = False
        self.stabilization_count = 0
        self.emergency_count = 0
        self.predictive_model = {
            'vx': 0.0,
            'vy': 0.0,
            'x': 0.0,
            'y': 0.0
        }
        self.state_machine = {
            'stabilizing': False,
            'approaching': False,
            'landing': False,
            'emergency': False
        }
        self.adaptive_gains = {
            'angle_kp': 3.1,
            'velocity_kp': 2.9,
            'position_kp': 2.6
        }
        self.fuel_efficiency = 0.0
        self.last_action = 0
        self.trajectory_prediction = deque(maxlen=10)
        self.crash_probability = 0.0
        self.thrust_profile = []
        self.entropy = 0.0
        self.gaussian_process = []
        self.memory = deque(maxlen=50)
        self.reward_history = deque(maxlen=50)
        self.uncertainty = 0.0
        self.control_mode = "adaptive"
        self.learning_rate = 0.3
        self.ensemble_weights = [0.35, 0.30, 0.35]
        self.ensemble_models = [
            self.model_a,
            self.model_b,
            self.model_c
        ]
        self.random_exploration = 0.04
        self.trajectory_buffer = deque(maxlen=15)
        self.uncertainty_threshold = 0.48
        self.fuel_budget = 75.0
        self.fuel_consumption = 0.0
        self.landing_zone_width = 0.18
        self.landing_zone_height = 0.10
        self.emergency_counter = 0
        self.trajectory_consistency = 0.0
        self.control_switch_counter = 0
        self.switch_threshold = 8
        
    def model_a(self, state):
        x, y, vx, vy, angle, angular_velocity, leg_left, leg_right = state
        return 1 if abs(vy) > 0.45 else 0
        
    def model_b(self, state):
        x, y, vx, vy, angle, angular_velocity, leg_left, leg_right = state
        return 2 if abs(x) > 0.20 and abs(vy) < 0.12 else 0
        
    def model_c(self, state):
        x, y, vx, vy, angle, angular_velocity, leg_left, leg_right = state
        return 3 if abs(angle) > 0.20 else 0
        
    def ensemble_predict(self, state):
        predictions = []
        for i, model in enumerate(self.ensemble_models):
            pred = model(state)
            if pred != 0:
                predictions.append((pred, self.ensemble_weights[i]))
        if not predictions:
            return 0
        weighted_sum = sum(p * w for p, w in predictions)
        total_weight = sum(w for _, w in predictions)
        if total_weight == 0:
            return 0
        return int(weighted_sum / total_weight)
        
    def calculate_entropy(self, state):
        x, y, vx, vy, angle, angular_velocity, leg_left, leg_right = state
        entropy = 0.0
        for val in [abs(x), abs(y), abs(vx), abs(vy), abs(angle)]:
            if val > 0:
                entropy -= val * np.log(val)
        return entropy
        
    def adaptive_gain_adjustment(self, state):
        entropy = self.calculate_entropy(state)
        self.adaptive_gains['angle_kp'] = 2.5 + entropy * 0.28
        self.adaptive_gains['velocity_kp'] = 3.0 + entropy * 0.20
        self.adaptive_gains['position_kp'] = 2.4 + entropy * 0.15
        
    def calculate_uncertainty(self, state):
        x, y, vx, vy, angle, angular_velocity, leg_left, leg_right = state
        uncertainty = 0.0
        uncertainty += abs(vx) * 0.15
        uncertainty += abs(vy) * 0.23
        uncertainty += abs(angle) * 0.24
        uncertainty += abs(x) * 0.10
        uncertainty += abs(y) * 0.07
        return min(1.0, uncertainty)
        
    def trajectory_consistency_check(self, state):
        self.trajectory_buffer.append(state)
        if len(self.trajectory_buffer) < 5:
            return 1.0
        recent_states = list(self.trajectory_buffer)[-5:]
        positions = [s[0] for s in recent_states]
        velocities = [s[2] for s in recent_states]
        angles = [s[4] for s in recent_states]
        pos_std = np.std(positions) if len(positions) > 1 else 0
        vel_std = np.std(velocities) if len(velocities) > 1 else 0
        angle_std = np.std(angles) if len(angles) > 1 else 0
        consistency = 1.0 - (pos_std + vel_std + angle_std) * 0.22
        return max(0.0, consistency)
        
    def uncertainty_based_control(self, state):
        self.uncertainty = self.calculate_uncertainty(state)
        self.trajectory_consistency = self.trajectory_consistency_check(state)
        if self.uncertainty > self.uncertainty_threshold:
            return self.ensemble_predict(state)
        else:
            return 0
            
    def dynamic_control_switching(self, state):
        self.control_switch_counter += 1
        if self.control_switch_counter > self.switch_threshold:
            self.control_mode = "adaptive" if self.control_mode == "ensemble" else "ensemble"
            self.control_switch_counter = 0
        if self.control_mode == "adaptive":
            return self.adaptive_control(state)
        else:
            return self.ensemble_predict(state)
            
    def adaptive_control(self, state):
        x, y, vx, vy, angle, angular_velocity, leg_left, leg_right = state
        
        # Landing phase - stabilize and land gently
        if leg_left and leg_right:
            return 0
            
        # Stabilization: correct tilt
        if abs(angle) > 0.20:
            if angle > 0:
                return 3  # Fire right engine to reduce tilt
            else:
                return 2  # Fire left engine to reduce tilt
                
        # Vertical descent control
        if abs(vy) > 0.35:
            if abs(vy) > 0.55:
                return 2  # Fire main engine to slow down
            else:
                # Reduce thrust to avoid overshooting
                return 0
                
        # Horizontal position control
        if abs(x) > 0.15:
            if x > 0:
                return 3  # Fire right engine to move left
            else:
                return 2  # Fire left engine to move right
                
        # Fine adjustment near landing
        if y < 0.28 and abs(vy) < 0.12:
            if abs(angle) > 0.06:
                if angle > 0:
                    return 3
                else:
                    return 2
            else:
                return 0
                
        return 0
        
    def calculate_fuel_consumption(self, action):
        fuel_cost = 0.0
        if action == 1:
            fuel_cost = 0.38
        elif action in [2, 3]:
            fuel_cost = 0.045
        return fuel_cost
        
    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg_left, leg_right = state
        
        # Early stabilization
        if y > 0.75 and abs(vy) > 0.38:
            if abs(angle) > 0.15:
                if angle > 0:
                    return 3  # Fire right engine to reduce tilt
                else:
                    return 2  # Fire left engine to reduce tilt
            else:
                return 0  # No thrust needed for stabilization
                
        # Descent control
        if y < 0.75 and abs(vy) > 0.35:
            if abs(vy) > 0.48:
                return 2  # Fire main engine to slow down
            else:
                return 0  # Reduce thrust
                
        # Approach control
        if abs(x) > 0.15:
            if x > 0:
                return 3  # Fire right engine to move left
            else:
                return 2  # Fire left engine to move right
                
        # Fine landing control
        if y < 0.25 and abs(vy) < 0.15:
            if abs(angle) > 0.08:
                if angle > 0:
                    return 3
                else:
                    return 2
            else:
                return 0
                
        # Landing phase
        if leg_left and leg_right:
            return 0
            
        return 0