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
    
    # Calculate angle from x, y (cos(theta), sin(theta))
    theta = math.atan2(y, x)
    
    # Define thresholds for stabilization phase (earlier and more permissive)
    upright_threshold = 0.20  # radians (increased for earlier stabilization)
    low_speed_threshold = 0.08  # rad/s (reduced to allow stabilization at lower velocities)
    blend_region = 0.50  # radians (wider region for smoother transition)
    
    # Determine stabilization phase based on angle and velocity
    # Only consider stabilization if velocity is low AND approaching upright
    in_stabilization_phase = abs(theta) < upright_threshold and abs(av) < low_speed_threshold
    
    # --- SWING-UP TORQUE ---
    # Reduced gain for smoother swing-up
    swing_up_gain = 0.25
    swing_up_torque = -swing_up_gain * x * av  # Energy-based swing-up torque
    
    # Enhanced low-speed guidance with adaptive nudge (higher exponent for faster response)
    nudge_exponent = 10.0
    nudge_strength = 1.0 * (1.0 - math.exp(-nudge_exponent * abs(av)))
    swing_up_torque += nudge_strength * math.sin(theta)
    
    # --- STABILIZATION TORQUE ---
    # Adaptive gains based on distance from upright
    if abs(theta) < 0.2:
        k1 = 8.0  # higher damping near upright to suppress oscillations
        k2 = 50.0  # very high stiffness for fast settling
    elif abs(theta) < 0.4:
        k1 = 5.0  # moderate damping
        k2 = 25.0  # increased stiffness for better damping in mid-range
    else:
        k1 = 3.5  # lower damping for swing-up
        k2 = 10.0  # lower stiffness to allow swinging
    
    stabilization_torque = -k1 * av - k2 * theta
    
    # Add a slightly reduced, position-dependent bias torque near upright to prevent stalling
    bias_strength = 0.4  # reduced from 0.6 to avoid over-correction
    if abs(theta) < 0.15:
        # Only apply bias if moving toward upright (velocity sign matches angle direction)
        if theta > 0 and av < 0 or theta < 0 and av > 0:
            stabilization_torque += bias_strength * math.sin(theta)
    
    # --- SMOOTH BLENDING ---
    # Calculate blend factor as a weighted average of angle and velocity proximity
    # Use steeper sigmoid functions for faster transition
    angle_blend = 1.0 / (1.0 + math.exp(-4.0 * (abs(theta) - upright_threshold + 0.05)))
    velocity_blend = 1.0 / (1.0 + math.exp(-5.0 * (abs(av) - low_speed_threshold + 0.1)))
    blend_factor = 0.5 * (angle_blend + velocity_blend)  # averaged for smoother transition
    
    # Apply blend factor with velocity direction awareness
    # Only blend if angle is within blend_region and velocity is not large enough to override stabilization
    if not in_stabilization_phase and abs(theta) < upright_threshold + blend_region:
        # Add velocity sign constraint: only blend if pendulum is moving toward upright
        if (theta > 0 and av < 0) or (theta < 0 and av > 0) or abs(av) < 0.05:
            torque = blend_factor * stabilization_torque + (1.0 - blend_factor) * swing_up_torque
        else:
            torque = swing_up_torque
    else:
        torque = stabilization_torque if in_stabilization_phase else swing_up_torque
    
    # Clamp torque to [-2.0, 2.0]
    torque = max(-2.0, min(2.0, torque))
    
    return torque

