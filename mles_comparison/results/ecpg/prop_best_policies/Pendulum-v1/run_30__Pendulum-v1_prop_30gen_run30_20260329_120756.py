import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.torque_limit = 2.0
        self.state_machine = 'swingup'
        self.swingup_start = 0
        self.trajectory_points = []
        self.trajectory_index = 0
        self.learning_rate = 0.01
        self.weights = np.random.normal(0, 0.1, 6)
        self.velocity_threshold = 2.5
        self.angle_threshold = 0.25
        self.stable_count = 0
        self.stable_threshold = 15
        self.max_angle = 0
        self.control_switch = 0
        self.pendulum_history = []
        self.prediction_horizon = 5
        self.adaptive_gain = 1.0
        self.anti_windup = 0.0
        self.reset_counter = 0
        self.target_theta = 0.0
        self.target_theta_dot = 0.0
        self.kp = 12.0
        self.kd = 3.5
        self.ki = 0.08
        self.integral = 0.0
        self.prev_error = 0.0
        self.swingup_threshold = 0.05
        self.stabilize_threshold = 0.01
        self.swingup_gain = 2.0
        self.stabilize_gain = 1.0
        
    def __call__(self, state):
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        
        theta = np.arctan2(sin_theta, cos_theta)
        
        while theta > np.pi:
            theta -= 2 * np.pi
        while theta < -np.pi:
            theta += 2 * np.pi
            
        self.pendulum_history.append([theta, theta_dot])
        if len(self.pendulum_history) > 30:
            self.pendulum_history.pop(0)
            
        # State machine control
        if self.state_machine == 'swingup':
            action = self.swingup_control(theta, theta_dot)
        elif self.state_machine == 'stabilize':
            action = self.stabilize_control(theta, theta_dot)
        else:
            action = self.adaptive_control(theta, theta_dot)
            
        action = np.clip(action, -self.torque_limit, self.torque_limit)
        return np.array([action])
        
    def swingup_control(self, theta, theta_dot):
        # Improved swingup with better torque direction and damping
        torque = 0.0
        
        # Apply torque in direction of swing
        if theta < 0:
            torque = 2.0
        else:
            torque = -2.0
            
        # Add gravity compensation
        gravity_comp = -1.5 * np.sin(theta)
        torque += gravity_comp
        
        # Add momentum compensation
        if abs(theta_dot) > 0.6:
            torque += 0.6 * np.sign(theta_dot)
            
        # Add damping when near vertical to prevent overshooting
        if abs(theta) < 0.1 and abs(theta_dot) > 0.25:
            damping = -0.3 * theta_dot
            torque += damping
            
        # Check for swingup completion
        if abs(theta) < self.swingup_threshold and abs(theta_dot) < self.swingup_threshold:
            self.state_machine = 'stabilize'
            self.target_theta = 0.0
            self.target_theta_dot = 0.0
            self.integral = 0.0
            self.prev_error = 0.0
            return 0.0
            
        return torque
        
    def stabilize_control(self, theta, theta_dot):
        # PID control for stabilization
        error = theta - self.target_theta
        self.integral += error * 0.01
        derivative = (error - self.prev_error) / 0.01
        
        # Anti-windup
        if self.integral > 8.0:
            self.integral = 8.0
        elif self.integral < -8.0:
            self.integral = -8.0
            
        action = self.kp * error + self.ki * self.integral + self.kd * derivative
        
        # Add adaptive gain based on angle
        if abs(theta) < 0.07:
            self.adaptive_gain = 2.5
        else:
            self.adaptive_gain = 1.2
            
        action *= self.adaptive_gain
        
        # Add anti-windup term
        action += self.anti_windup
        
        self.prev_error = error
        
        # Check for stability
        if abs(theta) < self.stabilize_threshold and abs(theta_dot) < self.stabilize_threshold:
            self.stable_count += 1
            if self.stable_count > self.stable_threshold:
                self.state_machine = 'adaptive'
                self.stable_count = 0
        else:
            self.stable_count = 0
            
        return action
        
    def adaptive_control(self, theta, theta_dot):
        # Adaptive controller with switching behavior
        if abs(theta) > 0.7:
            # High gain for large angles
            kp = 25.0
            kd = 6.0
        else:
            # Low gain for small angles
            kp = 12.0
            kd = 3.5
            
        # Dynamic gain adjustment based on velocity
        if abs(theta_dot) > self.velocity_threshold:
            gain_factor = 0.25
        else:
            gain_factor = 1.0
            
        kp *= gain_factor
        kd *= gain_factor
        
        # Add predictive component
        if len(self.pendulum_history) > 2:
            recent_theta = [x[0] for x in self.pendulum_history[-3:]]
            predicted_theta = np.polyfit(range(len(recent_theta)), recent_theta, 1)[0]
            action = -kp * theta - kd * theta_dot + predicted_theta * 0.15
        else:
            action = -kp * theta - kd * theta_dot
            
        # Add anti-windup
        self.anti_windup = 0.15 * (theta - np.arctan2(0, 1))
        
        # Add damping when near vertical
        if abs(theta) < 0.04 and abs(theta_dot) > 0.04:
            damping = -0.25 * theta_dot
            action += damping
            
        return action