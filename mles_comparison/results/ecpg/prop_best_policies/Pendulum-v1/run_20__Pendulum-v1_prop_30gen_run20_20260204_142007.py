import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp = 30.0
        self.kd = 8.0
        self.ki = 0.015
        self.integral_theta = 0.0
        self.prev_theta = 0.0
        self.torque_limit = 2.0
        self.swingup_threshold = 0.6
        self.swingup_gain = 4.0
        self.gravity_compensation = 2.4
        self.max_velocity = 8.0
        self.target_theta = 0.0
        self.damping_factor = 0.7
        self.swingup_phase = True
        self.upright_counter = 0
        self.last_action = 0.0
        self.adaptive_gain = 1.0
        self.swingup_start_angle = 0.38
        self.upright_threshold = 0.003
        self.velocity_threshold = 0.004
        self.oscillation_dampening = 0.8
        self.corrective_torque = 0.0
        self.stable_count = 0
        self.prev_error = 0.0
        self.prev_action = 0.0
        self.stabilization_gain = 0.0
        self.anti_windup = 0.0
        self.stable_window = 0
        self.last_theta = 0.0
        self.swingup_complete = False
        self.stabilization_start = 0
        self.integral_theta = 0.0
        self.prev_theta = 0.0
        self.prev_time = 0.0
        self.swingup_start_time = 0.0
        
    def __call__(self, state):
        # Extract state components
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        # Calculate theta from cos and sin
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Desired theta is 0 (upright position)
        error = self.target_theta - theta
        
        # Add integral term for steady-state error
        self.integral_theta += error * 0.01  # Assuming 100 steps per second
        integral_term = self.ki * self.integral_theta
        
        # PD control with integral
        action = self.kp * error + integral_term - self.kd * theta_dot
        
        # Apply torque limit
        action = np.clip(action, -self.torque_limit, self.torque_limit)
        
        # Gravity compensation for swingup
        gravity_torque = -self.gravity_compensation * sin_theta
        
        # Apply gravity compensation
        action += gravity_torque
        
        # Swingup control logic
        if abs(theta) > self.swingup_start_angle:
            # Apply additional torque to initiate swingup
            action += np.sign(theta) * self.swingup_gain
            
        # Additional torque to swing up when below horizontal
        if theta > self.swingup_threshold:  # Rod is below horizontal
            action += 4.1
            
        # Reduce torque when near upright to avoid overshooting
        if abs(theta) < self.upright_threshold:
            action *= 0.15
            
        # Apply extra torque when approaching upright from below
        if theta < -0.25 and theta_dot > 0:
            action += 1.0
            
        # Damping during high velocity
        if abs(theta_dot) > 1.5:
            action *= self.damping_factor
            
        # Improve swingup control with velocity-based adjustments
        if abs(theta) > 0.4 and abs(theta_dot) < 0.35:
            # When pendulum is far from upright but moving slowly, apply more torque
            action += np.sign(theta) * 1.2
            
        # Adjust for momentum direction
        if theta_dot * np.sign(theta) < 0:
            # Opposing motion - apply more torque to reverse direction
            action += np.sign(theta_dot) * 1.0
            
        # Adaptive gain adjustment based on angle
        if abs(theta) < 0.15:
            self.adaptive_gain = 0.35
        elif abs(theta) < 0.4:
            self.adaptive_gain = 1.15
        else:
            self.adaptive_gain = 1.25
            
        action *= self.adaptive_gain
        
        # Check if pendulum is upright for several consecutive steps
        if abs(theta) < self.upright_threshold and abs(theta_dot) < self.velocity_threshold:
            self.upright_counter += 1
        else:
            self.upright_counter = 0
            
        # If we've been upright for a while, reduce control effort
        if self.upright_counter > 35:
            action *= 0.01
            
        # Add small corrective torques to prevent drift
        if self.upright_counter > 25:
            # Small corrective torques based on previous action and current error
            action += 0.1 * np.sign(error) * (1.0 - abs(theta))
            action += 0.05 * theta_dot
            
        # Prevent oscillation around vertical down position
        if abs(theta) > 2.2 and abs(theta_dot) > 0.35:
            # Apply corrective torque to push towards upright
            action -= np.sign(theta_dot) * 1.1
            
        # Limit action to prevent over-control
        action = np.clip(action, -self.torque_limit, self.torque_limit)
        
        # Additional stabilization for final phase
        if self.upright_counter > 20:
            # Apply small corrective action to maintain position
            action += 0.03 * np.sign(error)
            
        # Anti-windup for integral term
        if abs(action) >= self.torque_limit:
            self.integral_theta -= error * 0.01
            
        # Reduce control effort near upright to avoid oscillations
        if abs(theta) < 0.015 and abs(theta_dot) < 0.04:
            action *= 0.1
            
        # Ensure stability near vertical
        if abs(theta) < 0.007:
            action -= 0.1 * theta_dot
            
        # Stabilization logic
        if abs(theta) < 0.003 and abs(theta_dot) < 0.015:
            self.stable_window += 1
            if self.stable_window > 25:
                action *= 0.7
        else:
            self.stable_window = 0
            
        # Force stabilization after swingup complete
        if self.upright_counter > 45 and self.stabilization_start == 0:
            self.stabilization_start = 1
            
        if self.stabilization_start == 1:
            # Apply more aggressive stabilization
            action += 0.03 * np.sign(error)
            action -= 0.12 * theta_dot
            
        return np.array([action])