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

    # Compute theta from x, y
    theta = math.atan2(y, x)

    # Normalize theta to [-pi, pi]
    while theta > math.pi:
        theta -= 2 * math.pi
    while theta < -math.pi:
        theta += 2 * math.pi

    # Compute angular momentum
    angular_momentum = abs(av)

    # Compute potential term (surrogate for energy deficit)
    potential_term = abs(math.sin(theta))

    # Compute transition weight with earlier blend and sharper sigmoid
    blend_center = 0.6  # Start stabilization earlier
    blend_width = 0.7
    transition_sigmoid = 1.0 / (1.0 + math.exp(-5.0 * (abs(theta) - blend_center) / blend_width))  # sharper slope
    blend_weight = transition_sigmoid  # 0 near upright, 1 near hanging

    # Compute swing-up torque with reduced base scaling
    torque_scale = 3.5 * (1.0 / (1.0 + 0.2 * angular_momentum))  # reduced from 4.0
    torque_direction = 1.0 if av > 0 else -1.0
    swing_up_torque = torque_direction * torque_scale * potential_term

    # Compute stabilization torque with higher gains
    damping_gain = 2.5 + 0.8 * angular_momentum  # increased base damping
    stabilization_torque = -12.0 * theta - damping_gain * av  # increased gain for theta from -10.0 to -12.0

    # Blend torques
    blended_torque = blend_weight * swing_up_torque + (1.0 - blend_weight) * stabilization_torque

    # Adaptive smoothing: increase smoothing during swing-up and even more during stabilization
    smoothing_gain = 0.7 * (1.0 - blend_weight) + 0.9 * blend_weight  # 0.7 during swing-up, 0.9 during stabilization
    smoothed_torque = smoothing_gain * last_action + (1.0 - smoothing_gain) * blended_torque

    # Clamp torque
    torque = max(-2.0, min(2.0, smoothed_torque))

    return torque

