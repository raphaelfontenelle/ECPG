import math
from math import atan2, atan, asin, acos, sin, cos, tan, sqrt, exp, log, tanh, pi, fabs, copysign, floor, ceil, hypot, degrees, radians
import numpy as np
from numpy import sign, clip
def choose_action(x: float, y: float, av: float, last_action: float) -> float:
    """
    Args:
        x: cos(theta), between [-1, 1]
        y: sin(theta), between [-1, 1]
        av: angular velocity of the pendulum, between [-8.0, 8.0]
        last_action: the last torque applied to the pendulum, a float between [-2.0, 2.0]

    Return:
         A float representing the torque to be applied to the pendulum.
         The value should be in the range of [-2.0, 2.0].
    """
    import math
    import numpy as np
    
    # State variables
    theta = math.atan2(y, x)
    theta_mag = abs(theta)
    cos_theta = x
    sin_theta = y
    
    # Initialize persistent variables
    if 'ga_initialized' not in choose_action.__dict__:
        choose_action.ga_initialized = True
        choose_action.prev_theta = theta
        choose_action.prev_av = av
        choose_action.generation = 0
        choose_action.population = []
        choose_action.fitness_history = []
        choose_action.tau_prev = 0.0
        choose_action.switch_threshold = 0.7
        choose_action.last_switch_time = 0.0
        
        # Initialize population with random parameters
        for _ in range(10):
            params = {
                'kp': np.random.uniform(20.0, 40.0),
                'kd': np.random.uniform(4.0, 8.0),
                'ki': np.random.uniform(0.1, 1.0),
                'gain_factor': np.random.uniform(2.0, 5.0),
                'switch_gain': np.random.uniform(0.5, 1.5)
            }
            choose_action.population.append(params)
    
    # Fuzzy logic controller
    def fuzzy_controller(theta, av, last_action):
        # Fuzzy membership functions
        def membership_low(x):
            return max(0, 1 - abs(x) / 0.5)
        
        def membership_medium(x):
            return max(0, 1 - abs(x - 0.5) / 0.5)
        
        def membership_high(x):
            return max(0, 1 - abs(x - 1.0) / 0.5)
        
        # Fuzzy sets for theta
        theta_low = membership_low(theta_mag)
        theta_medium = membership_medium(theta_mag)
        theta_high = membership_high(theta_mag)
        
        # Fuzzy sets for av
        av_low = membership_low(abs(av))
        av_medium = membership_medium(abs(av))
        av_high = membership_high(abs(av))
        
        # Rule base for torque calculation
        torque = 0.0
        
        # Swing-up rules
        if theta_mag > 0.7:
            # High energy needed for swing-up
            gain = 3.0 + 2.0 * (1.0 - theta_mag)
            torque = gain * av * (1.0 - cos_theta) + 0.5 * av * av * sin_theta
        else:
            # Stabilization rules
            # Simple PID-like control with fuzzy tuning
            error = -theta
            error_rate = -av
            
            # Get best parameters from current population
            best_params = choose_action.population[0]  # Simplified selection
            
            kp = best_params['kp']
            kd = best_params['kd']
            ki = best_params['ki']
            
            # Fuzzy PID with adaptive gains
            pid_torque = kp * error + kd * error_rate + ki * error * 0.05
            
            # Add feedforward term
            feedforward = 0.3 * av + 0.2 * error + 0.1 * (theta - choose_action.prev_theta)
            torque = pid_torque + feedforward
            
            # Anti-windup
            if theta_mag < 0.01 and abs(av) < 0.01:
                torque = 0.0
                
        return max(-2.0, min(2.0, torque))
    
    # Genetic algorithm update (simplified)
    if choose_action.generation % 50 == 0:
        # Simple parameter update based on performance
        if len(choose_action.fitness_history) > 1:
            # Update parameters based on last performance
            current_fitness = choose_action.fitness_history[-1]
            if current_fitness > 0.8:
                # Improve gains
                for params in choose_action.population:
                    params['kp'] = min(40.0, params['kp'] * 1.05)
                    params['kd'] = min(8.0, params['kd'] * 1.05)
                    params['gain_factor'] = min(5.0, params['gain_factor'] * 1.05)
    
    # Main control logic
    if theta_mag > choose_action.switch_threshold:
        # Swing-up phase with energy shaping
        gain = 3.5 + 1.5 * (1.0 - theta_mag)
        torque = gain * av * (1.0 - cos_theta) + 0.5 * av * av * sin_theta
        torque = max(-2.0, min(2.0, torque))
    else:
        # Stabilization phase with fuzzy control
        torque = fuzzy_controller(theta, av, last_action)
    
    # Update persistent variables
    choose_action.prev_theta = theta
    choose_action.prev_av = av
    choose_action.generation += 1
    
    return torque

