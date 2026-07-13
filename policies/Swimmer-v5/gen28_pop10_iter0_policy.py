import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.prev_velocity = 0.0
        self.prev_angles = np.zeros(2)
        self.prev_actions = np.zeros(2)
        self.timestep = 0
        self.phase = 0.0
        self.freq = 3.5
        self.wave_amplitude = 1.2
        self.wave_offset = 0.12
        self.stiffness = 45.0
        self.damping_coeff = 7.5
        self.max_torque = 1.0
        self.min_torque = -1.0
        self.smooth_factor = 0.25
        self.propulsion_bias = 0.35
        self.momentum_factor = 0.45
        self.steering_factor = 0.22
        self.bend_threshold = 0.16
        self.velocity_threshold_for_adjustment = 0.22
        self.energy_efficiency_factor = 0.92
        self.feedback_gain = 0.16
        self.control_history = []
        self.max_history = 6
        self.prev_forward_velocity = 0.0
        self.momentum_smoothing = 0.22
        self.wave_phase_shift = np.pi / 2.8
        self.adaptive_gain = 1.15
        self.steering_smoothing = 0.27
        self.propulsion_smoothing = 0.37
        self.stability_boost = 0.27
        self.wave_frequency_adjustment = 0.025
        
    def __call__(self, state):
        forward_velocity = state[3]
        rotor1_angle = state[1]
        rotor2_angle = state[2]
        rotor1_angular_vel = state[6]
        rotor2_angular_vel = state[7]
        
        self.phase += self.freq * 0.04 + self.wave_frequency_adjustment
        phase_sin = np.sin(self.phase)
        phase_cos = np.cos(self.phase)
        
        # Create traveling wave motion with phase shift for forward propulsion
        target_rotor1 = self.wave_amplitude * phase_sin
        target_rotor2 = -self.wave_amplitude * phase_cos
        
        # Add phase shift to create traveling wave effect
        target_rotor1 += self.wave_offset * np.sin(self.phase + self.wave_phase_shift)
        target_rotor2 += self.wave_offset * np.cos(self.phase + self.wave_phase_shift)
        
        # Bias toward forward motion by adjusting angles asymmetrically
        if self.phase > np.pi:
            target_rotor1 *= 1.06
            target_rotor2 *= 0.94
        else:
            target_rotor1 *= 0.94
            target_rotor2 *= 1.06
            
        # Add momentum bias to encourage forward motion
        if forward_velocity > self.velocity_threshold_for_adjustment:
            target_rotor1 += self.momentum_factor * np.sin(self.phase - np.pi/2)
            target_rotor2 += self.momentum_factor * np.cos(self.phase - np.pi/2)
            
        # PD control for each rotor
        kp = self.stiffness * self.adaptive_gain
        kd = self.damping_coeff
        
        error1 = target_rotor1 - rotor1_angle
        error2 = target_rotor2 - rotor2_angle
        
        derivative1 = rotor1_angular_vel
        derivative2 = rotor2_angular_vel
        
        action1 = kp * error1 - kd * derivative1
        action2 = kp * error2 - kd * derivative2
        
        # Add damping to prevent oscillations
        action1 -= 0.65 * rotor1_angular_vel
        action2 -= 0.65 * rotor2_angular_vel
        
        # Apply asymmetric propulsion bias to break symmetry
        if rotor1_angle > self.bend_threshold and rotor2_angle < -self.bend_threshold:
            action2 += self.propulsion_bias
        elif rotor1_angle < -self.bend_threshold and rotor2_angle > self.bend_threshold:
            action1 += self.propulsion_bias
            
        # Enhance propulsion during specific phases
        if self.phase > np.pi and self.phase < 2*np.pi:
            action2 += 0.52
            
        # Encourage midsection bending for better propulsion
        if abs(rotor1_angle) < 0.11 and abs(rotor2_angle) < 0.11:
            action1 += 0.52
            action2 -= 0.52
            
        # Maintain forward momentum
        if forward_velocity > 0.37:
            action1 += 0.27
            action2 += 0.27
            
        # Correct for leftward curvature
        if rotor1_angle < 0 and rotor2_angle < 0:
            action1 -= 0.22
            action2 -= 0.22
            
        # Ensure rightward motion
        if forward_velocity < 0.17:
            action1 += 0.32
            action2 += 0.32
            
        # Apply steering bias
        if forward_velocity > 0.27:
            action1 += self.steering_factor * np.sin(self.phase)
            action2 += self.steering_factor * np.cos(self.phase)
            
        # Apply smoothing to reduce abrupt transitions
        action1 = self.smooth_factor * action1 + (1 - self.smooth_factor) * self.prev_actions[0]
        action2 = self.smooth_factor * action2 + (1 - self.smooth_factor) * self.prev_actions[1]
        
        # Apply momentum-based adjustments
        if forward_velocity > self.velocity_threshold_for_adjustment:
            momentum_adjustment = (forward_velocity - self.prev_forward_velocity) * self.momentum_smoothing
            action1 += momentum_adjustment * 0.42
            action2 += momentum_adjustment * 0.42
            
        # Apply energy efficiency adjustments
        energy_efficiency = self.energy_efficiency_factor * (1.0 - np.abs(action1) * 0.016 - np.abs(action2) * 0.016)
        action1 *= energy_efficiency
        action2 *= energy_efficiency
        
        # Apply feedback control based on previous performance
        if len(self.control_history) > 0:
            recent_actions = np.array(self.control_history[-min(len(self.control_history), self.max_history):])
            avg_action = np.mean(recent_actions, axis=0)
            feedback_adjustment = self.feedback_gain * (action1 - avg_action[0]) + self.feedback_gain * (action2 - avg_action[1])
            action1 -= feedback_adjustment * 0.32
            action2 -= feedback_adjustment * 0.32
            
        action = np.array([action1, action2])
        action = np.clip(action, self.min_torque, self.max_torque)
        
        self.prev_velocity = forward_velocity
        self.prev_actions = action.copy()
        self.prev_forward_velocity = forward_velocity
        self.control_history.append(action.copy())
        if len(self.control_history) > self.max_history:
            self.control_history.pop(0)
        self.timestep += 1
        
        return action