import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.max_torque = 2.0
        self.target_theta = 0.0
        self.swingup_threshold = 0.3
        self.balance_threshold = 0.15
        self.stabilize_threshold = 0.03
        self.stable_threshold = 25
        self.stable_count = 0
        self.state_machine = 0  # 0: swingup, 1: balance, 2: stabilize
        self.prev_theta = 0.0
        self.prev_theta_dot = 0.0
        self.prev_action = 0.0
        self.integral = 0.0
        self.kp = 50.0
        self.kd = 12.0
        self.ki = 0.5
        self.stabilize_kp = 35.0
        self.stabilize_kd = 10.0
        self.stabilize_ki = 0.25
        self.stabilize_integral = 0.0
        self.swingup_timer = 0
        self.balance_timer = 0
        self.stabilize_counter = 0
        self.stabilize_active = False
        self.stabilize_start_time = 0
        self.stabilize_last_action = 0.0
        self.stabilize_action_history = []
        self.stabilize_action_history_size = 10
        self.stabilize_stable_count = 0
        self.stabilize_stable_threshold = 25
        self.stabilize_stable = False
        self.stabilize_target = 0.0
        self.stabilize_tolerance = 0.015
        self.stabilize_velocity_tolerance = 0.06
        self.stabilize_max_steps = 100

    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        theta = np.arctan2(sin_theta, cos_theta)
        
        # State machine logic
        if abs(theta) < self.balance_threshold and abs(theta_dot) < 0.1:
            self.state_machine = 1  # balance
        elif abs(theta) > 1.35:
            self.state_machine = 0  # swingup
        else:
            self.state_machine = 2  # stabilize
            
        if self.state_machine == 0:  # swingup
            # Apply torque to swing up based on angle and velocity
            if abs(theta) < 0.15 or abs(abs(theta) - np.pi) < 0.15:
                # Near bottom, apply strong torque to lift
                if theta_dot > 0:
                    action = self.max_torque * 0.85
                else:
                    action = -self.max_torque * 0.85
            else:
                # Apply torque to swing toward upright
                if abs(theta) > 0.7:
                    # Apply torque in direction of motion to gain energy
                    action = self.max_torque * 0.65 * np.sign(theta_dot)
                else:
                    # Apply torque to swing toward upright
                    if theta < 0:
                        action = self.max_torque * 0.85 * np.sign(theta)
                    else:
                        action = -self.max_torque * 0.85 * np.sign(theta)
            
            self.swingup_timer += 1
            if self.swingup_timer > 120:
                self.state_machine = 1
                
        elif self.state_machine == 1:  # balance
            # PID control for balancing
            error = self.target_theta - theta
            self.integral += error * 0.01
            self.integral = np.clip(self.integral, -5.0, 5.0)
            
            derivative = theta_dot - self.prev_theta_dot
            self.prev_theta_dot = theta_dot
            
            action = self.kp * error + self.kd * (-theta_dot) + self.ki * self.integral
            
            # Add predictive component
            if abs(theta) < 0.35 and abs(theta_dot) < 0.35:
                action += 0.4 * error
                
            self.balance_timer += 1
            
        else:  # stabilize
            # PID control for stabilization
            error = self.target_theta - theta
            self.stabilize_integral += error * 0.01
            self.stabilize_integral = np.clip(self.stabilize_integral, -5.0, 5.0)
            
            derivative = theta_dot - self.prev_theta_dot
            self.prev_theta_dot = theta_dot
            
            action = self.stabilize_kp * error + self.stabilize_kd * (-theta_dot) + self.stabilize_ki * self.stabilize_integral
            
            # Add damping near upright
            if abs(theta) < self.stabilize_threshold:
                action *= 0.08
            
            # Stabilization logic to prevent oscillation
            if abs(theta) > 0.03 and abs(theta_dot) > 0.03:
                # Apply corrective torque to reduce oscillation
                action -= 0.3 * theta_dot
                
            # Check for stabilization
            if abs(theta) < 0.006 and abs(theta_dot) < 0.006:
                self.stable_count += 1
            else:
                self.stable_count = 0
                
            if self.stable_count > self.stable_threshold:
                self.state_machine = 2  # stay in stabilize mode
                
        # Clip to valid range
        action = np.clip(action, -2.0, 2.0)
        
        # Add small random noise for exploration
        if np.random.random() < 0.015:
            action += np.random.uniform(-0.08, 0.08)
            
        return np.array([action])