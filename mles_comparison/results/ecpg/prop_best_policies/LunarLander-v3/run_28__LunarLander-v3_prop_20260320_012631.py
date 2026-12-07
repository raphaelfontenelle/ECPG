import numpy as np
from collections import deque
import random

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.state_history = deque(maxlen=10)
        self.action_history = deque(maxlen=10)
        self.fsm_state = 'DESCENT'
        self.landing_sequence = deque(maxlen=5)
        self.target_x = 0.0
        self.target_y = 0.0
        self.target_vx = 0.0
        self.target_vy = 0.0
        self.target_angle = 0.0
        self.landed = False
        self.landing_detected = False
        self.fuel_estimate = 1.0
        self.adaptive_gain = 1.0
        self.trajectory_predictor = []
        self.phase_counter = 0
        self.stabilization_threshold = 0.1
        self.emergency_counter = 0
        
        # State machine transitions
        self.transitions = {
            'DESCENT': ['STABILIZE', 'EMERGENCY'],
            'STABILIZE': ['LANDING', 'DESCENT'],
            'LANDING': ['FINISH', 'EMERGENCY'],
            'EMERGENCY': ['DESCENT', 'FINISH'],
            'FINISH': ['DESCENT']
        }
        
        # Adaptive parameters
        self.gains = {
            'vertical': 2.2,
            'horizontal': 1.8,
            'angular': 3.0,
            'stabilization': 1.0
        }
        
        # Landing phase thresholds
        self.thresholds = {
            'altitude': 0.25,
            'velocity': 0.35,
            'angle': 0.08,
            'distance': 0.08
        }
        
        # Emergency conditions
        self.emergency_conditions = {
            'high_velocity': 0.7,
            'high_angle': 0.45,
            'low_fuel': 0.12,
            'unstable': 0.25
        }
        
        # Action mapping
        self.action_map = {
            0: [0, 0],      # No thrust
            1: [-1, 0],     # Main engine
            2: [0, -1],     # Left thruster
            3: [0, 1]       # Right thruster
        }
        
        # Phase-based control
        self.phases = ['INITIAL', 'DECELERATION', 'ALIGNMENT', 'LANDING', 'FINISH']
        self.current_phase = 0
        self.phase_thresholds = [0.7, 0.4, 0.15, 0.03, 0.005]
        
        # Control parameters
        self.main_thrust_threshold = 0.1
        self.stabilization_threshold = 0.05
        self.landing_altitude_threshold = 0.05
        self.landing_velocity_threshold = 0.1
        self.landing_angle_threshold = 0.05
        
        # PID controllers
        self.pid_vertical = PIDController(2.0, 0.1, 0.0)
        self.pid_horizontal = PIDController(1.5, 0.05, 0.0)
        self.pid_angle = PIDController(1.5, 0.1, 0.0)
    
    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg0_contact, leg1_contact = state
        
        # Update state history
        self.state_history.append(state)
        
        # Detect landing
        if leg0_contact or leg1_contact:
            self.landing_detected = True
            if not self.landed:
                self.landed = True
                return 0
        
        # Emergency handling
        if self.emergency_check(state):
            self.fsm_state = 'EMERGENCY'
            self.emergency_counter += 1
            return self.emergency_control(state)
        
        # State machine logic
        if self.fsm_state == 'DESCENT':
            action = self.descent_control(state)
        elif self.fsm_state == 'STABILIZE':
            action = self.stabilize_control(state)
        elif self.fsm_state == 'LANDING':
            action = self.landing_control(state)
        elif self.fsm_state == 'EMERGENCY':
            action = self.emergency_control(state)
        elif self.fsm_state == 'FINISH':
            action = 0
        else:
            action = self.descent_control(state)
        
        # Update action history
        self.action_history.append(action)
        
        # Update state machine
        self.update_state_machine(state)
        
        # Adaptive gain adjustment
        self.adaptive_gain = self.calculate_adaptive_gain(state)
        
        return int(action)
    
    def emergency_check(self, state):
        x, y, vx, vy, angle, angular_velocity, leg0_contact, leg1_contact = state
        
        # Check for emergency conditions
        if abs(vy) > self.emergency_conditions['high_velocity']:
            return True
        if abs(angle) > self.emergency_conditions['high_angle']:
            return True
        if self.fuel_estimate < self.emergency_conditions['low_fuel']:
            return True
        if abs(angular_velocity) > self.emergency_conditions['unstable']:
            return True
        return False
    
    def emergency_control(self, state):
        x, y, vx, vy, angle, angular_velocity, leg0_contact, leg1_contact = state
        
        # Emergency stabilization
        if abs(angle) > 0.25:
            # Counter rotation
            if angle > 0:
                return 3  # Right thruster
            else:
                return 2  # Left thruster
        else:
            # Cut main thrust
            return 1  # Main engine off
    
    def descent_control(self, state):
        x, y, vx, vy, angle, angular_velocity, leg0_contact, leg1_contact = state
        
        # Use PID for vertical control
        thrust = self.pid_vertical.update(-vy, -0.5)
        thrust = np.clip(thrust, 0.0, 1.0)
        
        # Use PID for horizontal control
        side_thrust = self.pid_horizontal.update(x, 0.0)
        side_thrust = np.clip(side_thrust, -1.0, 1.0)
        
        # Apply thrust based on control signals
        if thrust > 0.5:
            return 1  # Main engine
        elif side_thrust > 0.1:
            return 3  # Right thruster
        elif side_thrust < -0.1:
            return 2  # Left thruster
        else:
            return 0  # No thrust
    
    def stabilize_control(self, state):
        x, y, vx, vy, angle, angular_velocity, leg0_contact, leg1_contact = state
        
        # Use PID for angle control
        angle_control = self.pid_angle.update(angle, 0.0)
        angle_control = np.clip(angle_control, -1.0, 1.0)
        
        # Use PID for horizontal control
        x_control = self.pid_horizontal.update(x, 0.0)
        x_control = np.clip(x_control, -1.0, 1.0)
        
        # Apply thrust based on control signals
        if abs(angle) > 0.08:
            if angle > 0:
                return 2  # Left thruster
            else:
                return 3  # Right thruster
        elif abs(x) > 0.03:
            if x > 0:
                return 2  # Left thruster
            else:
                return 3  # Right thruster
        else:
            return 0  # No thrust
    
    def landing_control(self, state):
        x, y, vx, vy, angle, angular_velocity, leg0_contact, leg1_contact = state
        
        # Use PID for vertical control
        thrust = self.pid_vertical.update(-vy, -0.1)
        thrust = np.clip(thrust, 0.0, 1.0)
        
        # Use PID for horizontal control
        side_thrust = self.pid_horizontal.update(x, 0.0)
        side_thrust = np.clip(side_thrust, -1.0, 1.0)
        
        # Use PID for angle control
        angle_control = self.pid_angle.update(angle, 0.0)
        angle_control = np.clip(angle_control, -1.0, 1.0)
        
        # Apply thrust based on control signals
        if thrust > 0.5:
            return 1  # Main engine
        elif abs(side_thrust) > 0.1:
            if side_thrust > 0:
                return 3  # Right thruster
            else:
                return 2  # Left thruster
        elif abs(angle_control) > 0.1:
            if angle_control > 0:
                return 2  # Left thruster
            else:
                return 3  # Right thruster
        else:
            return 0  # No thrust
    
    def pid_control(self, error, derivative, target, current, control_type):
        if control_type == 'vertical':
            kp = self.gains['vertical'] * self.adaptive_gain
            kd = 0.6
        elif control_type == 'horizontal':
            kp = self.gains['horizontal'] * self.adaptive_gain
            kd = 0.4
        elif control_type == 'angular':
            kp = self.gains['angular'] * self.adaptive_gain
            kd = 0.8
        else:
            kp = 1.0
            kd = 0.5
            
        control = kp * error + kd * derivative
        return np.clip(control, -1.0, 1.0)
    
    def determine_phase(self, altitude):
        for i, threshold in enumerate(self.phase_thresholds):
            if altitude > threshold:
                return i
        return len(self.phase_thresholds) - 1
    
    def update_state_machine(self, state):
        x, y, vx, vy, angle, angular_velocity, leg0_contact, leg1_contact = state
        
        # State transitions
        if self.fsm_state == 'DESCENT':
            if y < 0.4:
                self.fsm_state = 'STABILIZE'
        elif self.fsm_state == 'STABILIZE':
            if abs(vy) < 0.08 and abs(angle) < 0.03 and abs(x) < 0.03:
                self.fsm_state = 'LANDING'
        elif self.fsm_state == 'LANDING':
            if y < 0.03:
                self.fsm_state = 'FINISH'
    
    def calculate_adaptive_gain(self, state):
        x, y, vx, vy, angle, angular_velocity, leg0_contact, leg1_contact = state
        
        # Dynamic gain adjustment based on proximity to target
        distance = np.sqrt(x**2 + y**2)
        velocity = np.sqrt(vx**2 + vy**2)
        
        # Gain increases as we get closer to target
        gain = 1.0 + 0.6 * (1.0 - min(1.0, distance))
        
        # Gain decreases with velocity
        gain *= max(0.4, 1.0 - velocity * 0.6)
        
        return max(0.4, gain)

class PIDController:
    def __init__(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral = 0.0
        self.previous_error = 0.0
    
    def update(self, error, target):
        self.integral += error
        derivative = error - self.previous_error
        self.previous_error = error
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        return output