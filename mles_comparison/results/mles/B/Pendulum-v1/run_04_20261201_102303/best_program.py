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
    import numpy as np

    theta = np.arctan2(y, x)
    theta_abs = abs(theta)
    angle_from_upright = np.pi / 2 - theta_abs

    # Define state zones (wider transition zone for earlier damping)
    zone1_threshold = np.pi / 3  # ~60° (swing-up zone)
    zone2_threshold = np.pi / 12  # ~15° (wider transition zone for earlier stabilization)

    # Energy-based swing-up with higher coefficient and improved velocity feedback
    energy_term = 2.0 * (x - 1.0) * np.sign(-theta)  # Increased for faster swing-up
    vel_feedback_term = 0.1 * np.sign(av) * (1.0 - 0.1 * np.clip(abs(av), 0, 8.0))  # Increased for better momentum control

    if theta_abs >= zone1_threshold:
        # Zone 1: Energy-based swing-up with small damping
        torque = energy_term + vel_feedback_term
    elif theta_abs >= zone2_threshold:
        # Zone 2: Transition zone - smooth blend with reduced swing-up and higher stabilization gains
        swing_weight = (theta_abs - zone2_threshold) / (zone1_threshold - zone2_threshold)
        stab_weight = 1.0 - swing_weight

        # Reduced swing-up component and increased damping
        swing_torque = energy_term * 0.2 + vel_feedback_term * 0.3
        stab_torque = -12.0 * av - 50.0 * theta  # Increased gains for faster transition damping

        torque = swing_weight * swing_torque + stab_weight * stab_torque
    else:
        # Zone 3: Stabilization with high gains for fast settling
        torque = -15.0 * av - 60.0 * theta

    # Amplification factor kept at 0.8 to avoid saturation
    amplification = 0.8
    torque *= amplification

    # Smoother anti-windup with 0.9 smoothing to reduce torque bouncing further
    if torque > 1.9:
        torque = 1.9 + 0.9 * (last_action - 1.9)
    elif torque < -1.9:
        torque = -1.9 + 0.9 * (last_action + 1.9)

    # Clamp to bounds
    torque = np.clip(torque, -2.0, 2.0)

    return torque

