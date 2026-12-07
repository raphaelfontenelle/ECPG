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

    # Normalize angle
    theta = math.atan2(y, x)
    while theta > math.pi:
        theta -= 2 * math.pi
    while theta < -math.pi:
        theta += 2 * math.pi

    # Compute angle from upright (0 = upright)
    theta_upright = theta if theta <= math.pi/2 else theta - 2*math.pi

    # Compute angular momentum
    angular_momentum = av * (1.0 - x)
    
    # Compute energy metric
    energy = 0.5 * av * av + (1.0 - x)
    
    # Dynamic transition boundary with smoother switching
    transition_boundary = 0.4 + 0.3 * (1.0 / (1.0 + math.exp(-3.0 * angular_momentum)))
    transition_boundary = max(0.15, min(0.75, transition_boundary))
    
    # Swing-up phase
    if abs(theta_upright) > transition_boundary:
        torque_swing = 0.0
        
        # Energy-aware swing-up torque with momentum shaping
        if abs(angular_momentum) < 0.3:
            torque_swing = 2.0 * (1.0 - abs(x)) * (1.0 if x < 0 else -1.0)
        else:
            torque_swing = 1.4 * angular_momentum * (1.0 if x < 0 else -1.0)
        
        # Adaptive energy gain with bounded effect
        energy_gain = 1.0 + 0.8 * (1.0 - min(1.0, energy))
        torque_swing *= energy_gain
        
        # Enhanced predictive damping with adaptive coefficient
        predictive = 0.2 * (last_action - torque_swing)
        torque_swing += predictive
        
        # Adaptive hysteresis threshold based on system state
        hysteresis_threshold = 0.005 + 0.005 * (1.0 / (1.0 + math.exp(-2.0 * abs(angular_momentum))))
        if abs(torque_swing) < hysteresis_threshold:
            torque_swing = 0.0
            
        torque = torque_swing

    # Stabilization phase
    else:
        # Proximity and momentum factors with dynamic scaling
        proximity_factor = 1.0 - abs(theta_upright) / (math.pi/2)
        momentum_factor = 1.0 + 0.5 * (1.0 / (1.0 + math.exp(-2.5 * abs(angular_momentum))))
        
        # Dynamic gains with better convergence properties and bounded adaptation
        Kp = 30.0 * proximity_factor * momentum_factor + 2.0
        Kd = 20.0 * proximity_factor * momentum_factor + 1.5
        
        torque_feedback = -Kp * theta_upright - Kd * av
        
        # Dynamic feedforward term with momentum-aware scaling
        feedforward = 1.0 * theta_upright + 0.6 * av * momentum_factor
        
        # Improved predictive damping with adaptive coefficient
        predictive_damping = 0.5 * (last_action - torque_feedback)
        
        torque = torque_feedback + feedforward + predictive_damping
        
        # Saturation with adaptive bounds
        torque = max(-2.0, min(2.0, torque))
        
        # Adaptive hysteresis for stabilization
        hysteresis_threshold = 0.001 + 0.002 * (1.0 / (1.0 + math.exp(-2.0 * abs(av))))
        if abs(torque) < hysteresis_threshold:
            torque = 0.0

    return torque

