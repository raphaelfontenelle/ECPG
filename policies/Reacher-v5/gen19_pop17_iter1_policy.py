import numpy as np
from collections import deque
import random

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.weights = np.random.normal(0, 0.1, (10, 2))
        self.bias = np.random.normal(0, 0.1, (2,))
        self.memory = deque(maxlen=100)
        self.step_count = 0
        self.prev_error = np.zeros(2)
        self.integral_error = np.zeros(2)
        self.prev_action = np.zeros(2)
        self.max_velocity = 8.0
        self.min_distance_threshold = 0.01
        self.learning_rate = 0.01
        self.damping_factor = 0.5
        self.gain_modulator = 1.0
        self.target_history = deque(maxlen=20)
        self.trajectory_buffer = deque(maxlen=10)
        self.adaptive_gain = 1.0
        self.prev_target_x = 0.0
        self.prev_target_y = 0.0
        self.target_change_buffer = deque(maxlen=5)
        self.integration_gain = 0.1
        self.velocity_damping = 0.7
        self.control_smoothing = 0.8
        self.max_action_magnitude = 0.7
        self.velocity_limit = 4.0
        self.position_limit = 0.12
        self.error_threshold = 0.05
        self.smoothing_factor = 0.3
        self.gain_adaptation_rate = 0.01
        self.max_integral = 1.0
        self.min_integral = -1.0
        self.target_reached = False
        self.convergence_threshold = 0.02
        self.convergence_counter = 0
        self.max_convergence_steps = 30
        self.prev_distance = float('inf')
        self.convergence_window = deque(maxlen=10)
        self.use_inverse_kinematics = True
        self.kp_position = 3.0
        self.kd_position = 0.5
        self.kp_velocity = 0.2
        self.ki_position = 0.05
        self.max_velocity_limit = 6.0
        self.min_velocity_limit = 0.3
        self.velocity_adaptation_factor = 0.05
        self.stability_buffer = deque(maxlen=5)
        self.oscillation_threshold = 0.05
        self.reset_counter = 0
        self.max_reset_steps = 10
        self.use_trajectory_smoothing = True
        self.trajectory_smoothing_factor = 0.2
        self.min_control_signal = 0.01
        self.max_control_signal = 6.0
        self.joint_limit_softening = 0.9
        self.max_joint_angle = 2.3
        self.min_joint_angle = -2.3
        self.p_gain = 4.0
        self.d_gain = 1.0
        self.i_gain = 0.05
        self.max_control_output = 0.8
        self.min_control_output = -0.8
        self.use_adaptive_control = True
        self.adaptive_gain_factor = 0.9
        self.control_saturation = 0.95
        self.kp_position = 3.5
        self.kd_position = 0.6
        self.kp_velocity = 0.3
        self.ki_position = 0.06
        self.p_gain = 4.5
        self.d_gain = 1.1
        self.i_gain = 0.07
        self.integration_gain = 0.15
        self.velocity_damping = 0.6
        self.control_smoothing = 0.7
        self.max_action_magnitude = 0.8
        self.velocity_limit = 4.5
        self.convergence_threshold = 0.02
        self.max_convergence_steps = 25
        self.error_threshold = 0.04
        self.oscillation_threshold = 0.06
        self.max_velocity_limit = 6.5
        self.min_velocity_limit = 0.35
        self.velocity_adaptation_factor = 0.06
        self.adaptive_gain_factor = 0.92
        self.control_saturation = 0.97
    
    def _build_neural_network(self):
        return lambda x: np.tanh(np.dot(x, self.weights) + self.bias)
    
    def _calculate_inverse_kinematics(self, target_x, target_y):
        # Simple inverse kinematics for 2-link planar arm
        l1 = 0.1
        l2 = 0.1
        
        r = np.sqrt(target_x**2 + target_y**2)
        
        if r > (l1 + l2):
            theta2 = 0
            theta1 = np.arctan2(target_y, target_x)
        elif r < np.abs(l1 - l2):
            theta2 = 0
            theta1 = np.arctan2(target_y, target_x)
        else:
            cos_theta2 = (r**2 - l1**2 - l2**2) / (2 * l1 * l2)
            theta2 = np.arccos(np.clip(cos_theta2, -1, 1))
            theta1 = np.arctan2(target_y, target_x) - np.arctan2(l2 * np.sin(theta2), l1 + l2 * np.cos(theta2))
        
        return theta1, theta2
    
    def __call__(self, state):
        cos_j0 = state[0]
        cos_j1 = state[1]
        sin_j0 = state[2]
        sin_j1 = state[3]
        target_x = state[4]
        target_y = state[5]
        vel_j0 = state[6]
        vel_j1 = state[7]
        error_x = state[8]
        error_y = state[9]
        
        distance = np.sqrt(error_x**2 + error_y**2)
        self.target_history.append(distance)
        
        if len(self.target_history) >= 10:
            recent_avg = np.mean(list(self.target_history)[-10:])
            self.adaptive_gain = max(0.1, min(2.0, 1.0 + (recent_avg - 0.1) * 0.3))
        
        kp = self.p_gain * self.adaptive_gain
        kd = self.d_gain
        
        error = np.array([error_x, error_y])
        derivative_error = error - self.prev_error
        
        control_signal = kp * error - kd * derivative_error
        
        velocity_feedback = np.array([vel_j0, vel_j1])
        control_signal -= self.velocity_damping * velocity_feedback
        
        self.integral_error += error * self.integration_gain
        self.integral_error = np.clip(self.integral_error, self.min_integral, self.max_integral)
        integral_term = self.i_gain * self.integral_error
        control_signal += integral_term
        
        if self.use_inverse_kinematics:
            try:
                theta1_desired, theta2_desired = self._calculate_inverse_kinematics(target_x, target_y)
                current_theta1 = np.arctan2(sin_j0, cos_j0)
                current_theta2 = np.arctan2(sin_j1, cos_j1)
                
                joint_velocities = np.array([
                    (theta1_desired - current_theta1) * self.kp_position,
                    (theta2_desired - current_theta2) * self.kp_position
                ])
                
                joint_velocities -= self.kp_velocity * velocity_feedback
                control_signal += joint_velocities
                
            except:
                pass
        
        neural_input = np.array([cos_j0, cos_j1, sin_j0, sin_j1, target_x, target_y, vel_j0, vel_j1, error_x, error_y])
        neural_network = self._build_neural_network()
        neural_output = neural_network(neural_input)
        
        action = (1.0 - self.control_smoothing) * control_signal + self.control_smoothing * neural_output
        
        action *= (1.0 - self.damping_factor)
        
        action = np.clip(action, -self.max_action_magnitude, self.max_action_magnitude)
        
        current_velocity = np.abs(action - self.prev_action)
        if np.any(current_velocity > self.velocity_limit):
            action = self.prev_action + np.clip(action - self.prev_action, -self.velocity_limit, self.velocity_limit)
        
        self.prev_error = error.copy()
        
        self.memory.append(action)
        self.trajectory_buffer.append(action)
        self.step_count += 1
        
        self.prev_action = action.copy()
        
        if distance < self.convergence_threshold:
            self.convergence_counter += 1
        else:
            self.convergence_counter = 0
            
        if self.convergence_counter > self.max_convergence_steps:
            self.target_reached = True
            
        if distance < 0.03:
            self.velocity_limit = max(self.min_velocity_limit, self.velocity_limit * (1 - self.velocity_adaptation_factor))
        else:
            self.velocity_limit = min(self.max_velocity_limit, self.velocity_limit * (1 + self.velocity_adaptation_factor))
            
        if len(self.stability_buffer) >= 5:
            recent_errors = list(self.stability_buffer)[-5:]
            avg_error = np.mean(recent_errors)
            if avg_error > self.oscillation_threshold:
                self.reset_counter += 1
                if self.reset_counter > self.max_reset_steps:
                    action = np.zeros(2)
                    self.reset_counter = 0
            else:
                self.reset_counter = 0
        else:
            self.stability_buffer.append(distance)
            
        return action