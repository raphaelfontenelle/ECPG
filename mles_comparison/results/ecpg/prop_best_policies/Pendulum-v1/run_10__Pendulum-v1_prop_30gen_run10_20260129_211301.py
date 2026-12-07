import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp = 18.0
        self.kd = 5.0
        self.kp_up = 22.0
        self.kd_up = 7.0
        self.threshold = 0.12
        self.max_torque = 2.0
        self.swingup_threshold = 0.40
        self.integral_error = 0.0
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.swingup_started = False
        self.prev_action = 0.0
        self.stable_counter = 0
        self.stable_threshold = 25
        self.torque_accumulator = 0.0
        self.torque_decay = 0.96
        self.torque_min = 0.6
        self.oscillation_damping = 0.0
        self.stabilization_started = False
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        theta = np.arctan2(sin_theta, cos_theta)
        
        # Determine if we're close to upright
        upright = abs(theta) < self.threshold
        
        # Use different gains for swing-up vs stabilization
        kp = self.kp_up if not upright else self.kp
        kd = self.kd_up if not upright else self.kd
        
        # Calculate error (want to be at theta = 0)
        error = 0.0 - theta
        
        # PD control
        action = kp * error - kd * theta_dot
        
        # Add integral term for swing-up
        if not upright:
            self.integral_error += error * 0.01
            action += self.integral_error * 0.12
            
        # Scale torque based on angular velocity to prevent overshoot
        if upright:
            action *= (1.0 - np.abs(theta_dot) / 8.0)
        
        # Clip to valid range
        action = np.clip(action, -self.max_torque, self.max_torque)
        
        # Ensure we're applying torque in the right direction to swing up
        if not upright and abs(theta_dot) < 0.4:
            # Add a small corrective torque to initiate swing-up
            if theta > 0:
                action += 1.0
            else:
                action -= 1.0
                
        # Additional damping when near vertical
        if upright and abs(theta) < 0.12:
            action *= 0.35
            
        # If we're close to upright and have significant angular velocity, add damping
        if upright and abs(theta_dot) > 1.4:
            action -= 0.25 * np.sign(theta_dot)
            
        # If we're swinging down from the top, add corrective torque
        if abs(theta) > 0.72 and abs(theta_dot) < 0.35:
            if theta > 0:
                action -= 0.35
            else:
                action += 0.35
                
        # Ensure we're not applying torque in the wrong direction for swingup
        if not upright and abs(theta) > 0.52:
            if theta_dot * theta > 0:  # If moving in same direction as angle
                action *= 0.22
                
        # Correct for downward swing
        if not upright and theta > 0.52 and theta_dot > 0:
            action += 0.65
        elif not upright and theta < -0.52 and theta_dot < 0:
            action -= 0.65
            
        # Add torque when approaching vertical from below to prevent oscillation
        if not upright and abs(theta) < 0.22 and abs(theta_dot) < 0.32:
            if theta_dot > 0:
                action += 0.35
            else:
                action -= 0.35
                
        # Add small corrective torque when near upright to stabilize
        if upright and abs(theta) < 0.045:
            action *= 0.65
            
        # Prevent oscillation by adjusting action based on previous error
        if not upright and abs(theta) > 0.32 and abs(theta_dot) < 0.52:
            if abs(theta - self.prev_theta) < 0.012:
                action *= 0.58
                
        # Force swing-up if we're near horizontal and not moving
        if abs(theta) > 0.92 and abs(theta_dot) < 0.12:
            action = np.sign(theta) * 1.70
            
        # Prevent settling in down position
        if abs(theta) < 0.12 and abs(theta_dot) < 0.12 and not upright:
            action += np.sign(theta_dot) * 0.35
            
        # Apply additional torque when approaching vertical from below
        if abs(theta) < 0.22 and theta_dot < -0.52:
            action += 0.65
            
        # Apply additional torque when approaching vertical from above
        if abs(theta) < 0.22 and theta_dot > 0.52:
            action -= 0.65
            
        # Apply oscillating correction for stabilization
        if upright:
            # Add small oscillating torque to prevent drift
            oscillation = 0.09 * np.sin(3.2 * np.abs(theta)) * np.sign(theta_dot)
            action += oscillation
            
        # Stabilization counter
        if upright and abs(theta) < 0.045:
            self.stable_counter += 1
        else:
            self.stable_counter = 0
            
        # Ensure stable control
        if self.stable_counter > self.stable_threshold:
            # Apply stronger stabilization
            action *= 0.45
            
        # Apply torque to counter gravity when pendulum is near vertical
        if abs(theta) < 0.32 and abs(theta_dot) < 1.02:
            # Add small upward torque to prevent falling
            if theta > 0:
                action -= 0.23
            else:
                action += 0.23
                
        # Add torque to swing up when approaching vertical from below
        if theta < -0.22 and theta_dot > 0.52:
            action += 0.55
            
        # Add torque to swing up when approaching vertical from above
        if theta > 0.22 and theta_dot < -0.52:
            action -= 0.55
            
        # Ensure sufficient torque for swingup
        if not upright and abs(theta) < 0.82:
            if abs(theta_dot) < 0.32:
                action += np.sign(theta) * 0.48
                
        # Apply torque based on angular velocity for swingup
        if not upright and abs(theta_dot) > 0.52:
            if theta_dot > 0:
                action += 0.38
            else:
                action -= 0.38
                
        # Apply torque to prevent oscillation at vertical
        if upright and abs(theta) < 0.12 and abs(theta_dot) > 0.22:
            action -= 0.18 * np.sign(theta_dot)
            
        # Add oscillation to help stabilize at upright
        if upright and abs(theta) < 0.045:
            action += 0.09 * np.sin(4.2 * np.abs(theta))
            
        # Apply torque to correct for drift
        if upright and abs(theta) > 0.022:
            action -= 0.09 * np.sign(theta)
            
        # Apply torque to counteract gravity when near vertical
        if abs(theta) < 0.12 and abs(theta_dot) < 0.12:
            action += 0.18 * np.sign(theta)
            
        # Apply small torque to maintain swingup
        if not upright and abs(theta) > 0.22:
            action += 0.09 * np.sign(theta)
            
        # Ensure we're applying torque to swing up
        if abs(theta) > 0.12 and abs(theta_dot) < 0.52:
            if theta > 0:
                action += 0.28
            else:
                action -= 0.28
                
        # Add oscillation damping
        if upright and abs(theta) > 0.052 and abs(theta_dot) < 0.52:
            action -= 0.04 * np.sign(theta)
            
        # Apply additional damping when oscillating
        if upright and abs(theta) > 0.032 and abs(theta_dot) > 0.12:
            action -= 0.14 * np.sign(theta_dot)
            
        # Apply corrective torque based on angular velocity
        if upright and abs(theta_dot) > 0.32:
            action -= 0.18 * np.sign(theta_dot)
            
        # Apply torque to prevent oscillation at vertical
        if upright and abs(theta) > 0.022 and abs(theta_dot) < 0.12:
            action -= 0.04 * np.sign(theta)
            
        # Apply small corrective torque for stabilization
        if upright and abs(theta) < 0.032:
            action *= 0.88
            
        # Apply torque to counteract drift
        if upright and abs(theta) > 0.012:
            action -= 0.04 * np.sign(theta)
            
        # Apply oscillation correction
        if upright and abs(theta) < 0.022:
            action += 0.018 * np.sin(5.2 * theta)
            
        # Ensure we're applying torque to swing up
        if not upright and abs(theta) < 0.32 and abs(theta_dot) < 0.22:
            action += 0.18 * np.sign(theta)
            
        # Apply corrective torque for swingup
        if not upright and abs(theta) > 0.42:
            if theta > 0:
                action += 0.28
            else:
                action -= 0.28
                
        # Apply torque to prevent oscillation
        if upright and abs(theta) > 0.022:
            action -= 0.04 * np.sign(theta)
            
        # Apply additional damping
        if upright and abs(theta_dot) > 0.12:
            action -= 0.09 * np.sign(theta_dot)
            
        self.prev_theta = theta
        self.prev_theta_dot = theta_dot
        self.prev_action = action
        
        return np.array([action])