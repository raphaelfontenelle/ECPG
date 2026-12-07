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
    
    theta = math.atan2(y, x)
    
    # Tighter thresholds for earlier and more precise stabilization
    upright_threshold = 0.05  # radians
    low_speed_threshold = 0.05  # rad/s
    blend_region = 0.4  # radians (slightly wider for smoother transition)

    # Determine which phase we are in
    in_stabilization_phase = abs(theta) < upright_threshold and abs(av) < low_speed_threshold

    # Reduced swing-up gain for less aggressive swing-up
    swing_up_torque = -0.30 * x * av

    # Stronger velocity-modulated bias for better low-speed guidance
    nudge_strength = 1.0 * (1.0 - math.exp(-10.0 * abs(av)))
    swing_up_torque += nudge_strength * math.sin(theta)

    # Tuned stabilization gains: lower near upright to prevent oscillations
    if abs(theta) < 0.15:
        k1 = 4.0  # moderate velocity damping
        k2 = 20.0  # reduced stiffness near upright for smoother settling
    elif abs(theta) < 0.4:
        k1 = 3.5
        k2 = 12.0  # moderately reduced stiffness in mid-range
    else:
        k1 = 2.5
        k2 = 6.0

    stabilization_torque = -k1 * av - k2 * theta

    # Slightly reduced bias torque near upright to avoid overcorrection
    if abs(theta) < 0.1:
        stabilization_torque += 0.2 * math.sin(theta)

    # Smoother transition with less steep sigmoid and wider blend region
    if not in_stabilization_phase and abs(theta) < upright_threshold + blend_region:
        angle_blend = 1.0 / (1.0 + math.exp(-3.0 * (abs(theta) - upright_threshold)))
        velocity_blend = 1.0 / (1.0 + math.exp(-3.0 * (abs(av) - low_speed_threshold + 0.05)))
        blend_factor = 0.5 * (angle_blend + velocity_blend)
        torque = blend_factor * stabilization_torque + (1.0 - blend_factor) * swing_up_torque
    else:
        torque = swing_up_torque if not in_stabilization_phase else stabilization_torque

    # Clamp torque to bounds
    torque = max(-2.0, min(2.0, torque))

    return torque

