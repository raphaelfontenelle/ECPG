import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp = 25.0
        self.kd = 8.0
        self.ki = 0.3
        self.max_torque = 2.0
        self.target_theta = 0.0
        self.prev_theta = 0.0
        self.prev_action = 0.0
        self.integral_error = 0.0
        self.prev_error = 0.0
        self.damping_factor = 0.0
        self.swingup_phase = True
        self.stable_phase = False
        self.swingup_counter = 0
        self.stable_counter = 0
        self.prev_theta_dot = 0.0
        self.torque_sign = 1.0
        self.stabilization_threshold = 0.05
        self.stable_window = 0
        self.stable_target = 0.0
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        # Calculate theta from cos and sin
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Calculate error
        error = self.target_theta - theta
        
        # Normalize error to [-pi, pi]
        while error > np.pi:
            error -= 2 * np.pi
        while error < -np.pi:
            error += 2 * np.pi
            
        # PD control with integral term for better stability
        self.integral_error += error * 0.01
        self.integral_error = np.clip(self.integral_error, -1.0, 1.0)
        
        # Proportional term
        proportional = self.kp * error
        
        # Derivative term
        derivative = self.kd * theta_dot
        
        # Integral term
        integral = self.ki * self.integral_error
        
        # Combine terms
        action = proportional - derivative + integral
        
        # Apply torque limit
        action = np.clip(action, -self.max_torque, self.max_torque)
        
        # Determine swingup vs stable phase
        if abs(theta) < 0.1 and abs(theta_dot) < 0.5:
            self.stable_phase = True
            self.swingup_phase = False
            self.stable_counter += 1
        elif abs(theta) > np.pi/2:
            self.swingup_phase = True
            self.stable_phase = False
            self.stable_counter = 0
        else:
            self.stable_counter = 0
            if self.stable_counter > 10:
                self.swingup_phase = False
                self.stable_phase = True
            
        # Swing-up control logic
        if self.swingup_phase:
            # Apply more aggressive control during swingup
            if abs(theta) < np.pi/4:
                action *= 2.0
            elif abs(theta) < np.pi/2:
                action *= 1.5
            else:
                action *= 1.1
                
            # Ensure torque is applied in correct direction to swing up
            if theta > 0 and theta_dot > 0:
                action = max(action, 0.0)
            elif theta < 0 and theta_dot < 0:
                action = min(action, 0.0)
                
            # Add extra torque when near horizontal to accelerate swingup
            if abs(theta) > 0.95:
                action += np.sign(theta_dot) * 1.2
                
        # Stabilization control logic
        if self.stable_phase:
            # Reduce torque to prevent overshoot
            action *= 0.3
            
            # Add small corrective torques
            corrective = 0.02 * np.sin(10 * theta_dot)
            action += corrective
            
            # Additional damping near upright position
            if abs(theta) < 0.01 and abs(theta_dot) > 1.5:
                action *= 0.4
                
            # Prevent oscillation near upright
            if abs(theta) < 0.003 and abs(theta_dot) > 0.6:
                action *= 0.2
                
            # Reduce torque during horizontal transition
            if abs(theta) > np.pi/4 and abs(theta) < np.pi/2:
                action *= 0.7
                
            # Ensure stabilization at upright position
            if abs(theta) < 0.0005 and abs(theta_dot) < 0.005:
                action = 0.0
                
        # Improve swingup by adjusting initial torque
        if self.swingup_phase and abs(theta) < 0.2 and abs(theta_dot) < 0.5:
            # Reduce initial torque to prevent counterproductive swing
            action *= 0.5
            
        # Apply proportional damping based on angle from vertical
        if self.stable_phase:
            # Increase damping as we approach vertical
            damping = 1.0 - abs(theta) / (np.pi/2)
            damping = max(0.1, damping)
            action *= damping
            
        # Add adaptive control based on phase
        if self.swingup_phase:
            # During swingup, apply torque based on angle and velocity
            if abs(theta) < np.pi/3:
                # Apply torque in direction of velocity to accelerate swing
                action += np.sign(theta_dot) * 0.8
            else:
                # Apply torque to correct angle
                action += np.sign(theta) * 0.5
                
        # Fix for incorrect torque direction
        if abs(theta) > np.pi/2 and abs(theta_dot) < 1.0:
            action = -action
            
        # Enhanced stabilization near upright
        if self.stable_phase:
            # Apply corrective torque when angle is small but not zero
            if abs(theta) < 0.05 and abs(theta_dot) < 0.5:
                # Use PD control for fine stabilization
                action = -self.kp * theta - self.kd * theta_dot
                action = np.clip(action, -self.max_torque, self.max_torque)
                self.stable_window += 1
                if self.stable_window > 50:
                    # Final stabilization
                    action = -self.kp * theta - self.kd * theta_dot
                    action = np.clip(action, -self.max_torque, self.max_torque)
            else:
                self.stable_window = 0
                
        # Early stabilization
        if abs(theta) < 0.02 and abs(theta_dot) < 0.2:
            action *= 0.2
            
        return np.full(self.action_dims, action)