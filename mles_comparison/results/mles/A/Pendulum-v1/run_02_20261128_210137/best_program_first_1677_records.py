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

    # Compute angular momentum (proportional to av * (1-x) for pendulum dynamics)
    angular_momentum = av * (1.0 - x)
    
    # Compute energy metric (approximate potential + kinetic)
    energy = 0.5 * av * av + (1.0 - x)
    
    # Phase transition boundary using a learned function based on angular momentum and energy
    # This function learns to switch between swing-up and stabilization based on system state
    transition_boundary = 0.4 + 0.3 * (1.0 / (1.0 + math.exp(-3.0 * angular_momentum)))  # Sigmoid-based transition
    transition_boundary = max(0.1, min(0.7, transition_boundary))  # Clamp between 0.1 and 0.7
    
    # Swing-up phase: Energy-based control with momentum-aware gain scheduling
    if abs(theta_upright) > transition_boundary:
        # Energy pumping using a momentum-aware control law
        torque_swing = 0.0
        
        # Use momentum to guide the control input
        if abs(angular_momentum) < 0.3:  # Low momentum, focus on energy input
            # Apply torque proportional to the angle and momentum direction
            torque_swing = 2.0 * (1.0 - abs(x)) * (1.0 if x < 0 else -1.0)
        else:  # High momentum, use momentum direction for guidance
            torque_swing = 1.5 * angular_momentum * (1.0 if x < 0 else -1.0)
        
        # Adaptive gain based on energy level
        energy_gain = 1.0 + 0.8 * (1.0 - min(1.0, energy))  # Higher gain when energy is low
        torque_swing *= energy_gain
        
        # Add predictive term based on last action and momentum
        predictive = 0.1 * (last_action - torque_swing)  # Use previous action for prediction
        torque_swing += predictive
        
        # Add small hysteresis to reduce chattering
        if abs(torque_swing) < 0.005:
            torque_swing = 0.0
            
        torque = torque_swing

    # Stabilization phase: Adaptive LQR with momentum-aware feedback
    else:
        # Adaptive gains based on proximity to upright and momentum
        proximity_factor = 1.0 - abs(theta_upright) / (math.pi/2)
        
        # Momentum-aware gain scheduling
        momentum_factor = 1.0 + 0.5 * (1.0 / (1.0 + math.exp(-2.0 * abs(angular_momentum))))
        
        Kp = 20.0 * proximity_factor * momentum_factor + 3.0  # Increasing stiffness near upright
        Kd = 15.0 * proximity_factor * momentum_factor + 1.5   # Increasing damping near upright
        
        # Feedback linearization control
        torque_feedback = -Kp * theta_upright - Kd * av
        
        # Add momentum-aware feedforward term
        feedforward = 0.8 * theta_upright + 0.4 * av * momentum_factor
        
        # Add predictive damping for faster convergence
        predictive_damping = 0.3 * (last_action - torque_feedback)
        
        # Combine all terms
        torque = torque_feedback + feedforward + predictive_damping
        
        # Limit torque with smooth saturation
        torque = max(-2.0, min(2.0, torque))
        
        # Add small hysteresis to prevent oscillation
        if abs(torque) < 0.002:
            torque = 0.0

    return torque

