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

    # Compute angle and energy
    theta = math.atan2(y, x)
    energy = 0.5 * av * av + (1 - x)
    
    # Normalized angle for control
    normalized_theta = theta / math.pi
    
    # Swing-up phase thresholds
    energy_threshold = 0.75 + 0.02 * (1 - abs(x))
    angle_threshold = 0.13 * (1 + 0.01 * abs(av))
    upright_threshold = 0.008 * (1 + 0.003 * abs(av))
    
    # Smooth transition sigmoid with dynamic slope
    transition_sigmoid = 1.0 / (1.0 + math.exp(-30.0 * (abs(normalized_theta) - 0.1)))
    
    # Swing-up phase
    if energy < energy_threshold and abs(theta) > angle_threshold:
        # Energy target with dynamic scaling
        target_energy = 1.0 + 0.12 * (1 - abs(x))
        energy_error = target_energy - energy
        
        # Energy shaping torque with momentum-aware gain
        torque = 5.5 * energy_error * av
        
        # Angle alignment term
        angle_align = 2.3 * theta * av
        torque += angle_align
        
        # Feedforward based on momentum and angle
        momentum_ff = 1.8 * av * (1 - abs(x))
        torque += momentum_ff
        
        # Directional correction
        if av * y > 0:
            torque += 0.5 * av * (1 - abs(x))
        
        # Predictive feedforward term with dynamic weight
        predictive_term = 0.35 * last_action * (1 - abs(normalized_theta))
        torque += predictive_term
        
        # Dynamic torque saturation
        max_torque = 2.6 * (1 - 0.1 * abs(av) / 8.0) * (1 + 0.04 * energy)
        torque = max(-max_torque, min(max_torque, torque))
        
    # Stabilization phase
    else:
        # Adaptive PID gains with dynamic adjustment based on proximity and velocity
        kp_base = 13.0
        kd_base = 9.0
        
        # Gain factor based on proximity to upright and velocity
        gain_factor = 1.0 + 1.8 * (1 - abs(theta))
        if abs(av) > 5.0:
            gain_factor *= 0.65
            
        # Proximity weighting
        proximity_factor = max(0.1, 1.0 - abs(normalized_theta) / 0.11)
        gain_factor *= proximity_factor
        
        Kp = kp_base * gain_factor
        Kd = kd_base * gain_factor
        
        # Feedback control
        feedback = -Kp * theta - Kd * av
        
        # Predictive feedforward
        predictive_ff = 0.85 * last_action * (1 - abs(normalized_theta))
        torque = feedback + predictive_ff
        
        # Adaptive damping near upright
        if abs(theta) < upright_threshold:
            damping_factor = 0.96 + 0.04 * (1 - abs(theta) / upright_threshold)
            torque *= damping_factor
            
        # Smooth transition to stabilize
        torque *= (1 - transition_sigmoid) + 0.15 * transition_sigmoid
        
        # Dynamic torque saturation
        max_torque = 2.4 * (1 - 0.14 * abs(av) / 8.0)
        torque = max(-max_torque, min(max_torque, torque))
        
        # Add smoothing term to reduce overshoot
        smoothing_term = 0.12 * (last_action - torque) * (1 - abs(normalized_theta) / 0.11)
        torque += smoothing_term

    # Final torque saturation
    torque = max(-2.0, min(2.0, torque))
    
    # Adaptive hysteresis with dynamic threshold
    hysteresis_threshold = 0.0025 + 0.0009 * abs(av) + 0.0003 * abs(energy)
    if abs(torque) < hysteresis_threshold:
        torque = 0.0
        
    return torque

