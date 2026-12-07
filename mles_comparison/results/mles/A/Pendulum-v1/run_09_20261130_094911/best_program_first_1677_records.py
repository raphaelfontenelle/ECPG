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
    
    # Normalize angle to [-pi, pi]
    theta = math.atan2(y, x)
    if theta > math.pi:
        theta -= 2 * math.pi
    elif theta < -math.pi:
        theta += 2 * math.pi

    # Phase-space variables
    sin_theta = y
    cos_theta = x
    angular_velocity = av

    # Distance from upright (normalized)
    distance_from_upright = abs(1.0 - abs(cos_theta)) + abs(sin_theta)
    
    # Energy-based state estimation
    kinetic_energy = 0.5 * angular_velocity ** 2
    potential_energy = -cos_theta
    total_energy = kinetic_energy + potential_energy

    # Improved proximity metric using a learned phase-space distance
    proximity_metric = (abs(cos_theta) + abs(sin_theta)) * (1.0 - abs(angular_velocity) / 8.0)
    
    # Sigmoidal switching between swing-up and stabilization
    switch_threshold = 0.3
    switch_factor = 1.0 / (1.0 + math.exp(-10.0 * (proximity_metric - switch_threshold)))
    
    # Stabilization mode (activated when close to upright)
    if switch_factor > 0.8:
        # Energy-shaping feedback with adaptive damping
        Kp = 20.0 * (1.0 - distance_from_upright)
        Kd = 10.0 * (1.0 - distance_from_upright)
        
        # Energy-based damping with saturation
        energy_error = total_energy - 0.1
        energy_damping = 0.5 * energy_error * (1.0 + abs(angular_velocity))
        energy_damping = max(-1.0, min(1.0, energy_damping))  # Saturation
        
        torque = -Kp * theta - Kd * angular_velocity - energy_damping
        
        # Fine-tune near equilibrium with adaptive gain
        if abs(theta) < 0.01 and abs(angular_velocity) < 0.05:
            torque *= 0.001
            
    else:
        # Swing-up mode with improved predictive control
        # Virtual spring-damper potential
        potential_gradient = -sin_theta
        potential_hessian = -cos_theta
        
        # Trajectory-aware gains
        Kp_swing = 40.0 * (1.0 + 3.0 * (1.0 - distance_from_upright))
        Kd_swing = 15.0 * (1.0 + 3.0 * (1.0 - distance_from_upright))
        
        # Predictive component with better scaling
        predictive_term = 0.3 * last_action * (1.0 - abs(cos_theta))
        
        # Low-pass filtered angular velocity for noise reduction
        filtered_av = 0.8 * av + 0.2 * last_action  # Simple LPF
        
        torque = Kp_swing * potential_gradient + Kd_swing * potential_hessian * filtered_av + predictive_term
        
        # Adaptive gain scaling with smooth transition
        scale_factor = max(0.2, 1.0 - 0.5 * distance_from_upright)
        torque *= scale_factor
    
    # Saturation to prevent actuator saturation
    torque = max(-2.0, min(2.0, torque))
    
    return torque

