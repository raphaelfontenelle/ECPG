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
    if theta > math.pi:
        theta -= 2 * math.pi
    elif theta < -math.pi:
        theta += 2 * math.pi

    theta_norm = theta

    # Define control zones with tighter thresholds
    is_near_upright = abs(theta_norm) < 0.05
    is_reversing = (theta_norm > 0 and av < 0) or (theta_norm < 0 and av > 0)
    is_far_from_upright = abs(theta_norm) > 1.0  # Reduced from 1.3
    is_leaning_away = (theta_norm > 0 and av > 0) or (theta_norm < 0 and av < 0)

    # Fuzzy weights with adjusted divisor
    velocity_weight = max(0.0, min(1.0, abs(av) / 6.0))  # Divisor reduced from 8.0
    position_weight = max(0.0, min(1.0, 1.0 - abs(theta_norm) / math.pi))
    position_weight = position_weight * (0.8 if is_far_from_upright else 1.0)  # Slightly increased from 0.7

    # Base torque
    torque_base = 0.0

    # Far from upright and moving away: stronger torque for faster swing-up
    if is_far_from_upright and is_leaning_away:
        if abs(av) > 0.1:
            torque_base = 1.5 * (av / abs(av))  # Increased from 1.0
        else:
            torque_base = 1.5 * (1.0 if theta_norm > 0 else -1.0)

    # Far and reversing: gentler counter-torque to avoid abrupt stops
    elif is_far_from_upright and is_reversing:
        if abs(theta_norm) > 0.1:
            torque_base = -0.1 * (theta_norm / abs(theta_norm))
        else:
            torque_base = -0.1 * (1.0 if theta_norm > 0 else -1.0)

    # Moderate swing: increased P and D gains for faster convergence and better damping
    elif abs(theta_norm) >= 0.05 and abs(theta_norm) < 1.0:
        torque_p = -8.0 * theta_norm * position_weight  # Increased from 6.0
        torque_d = -6.0 * av * velocity_weight  # Increased from 4.5
        torque_base = torque_p + torque_d

    # Near upright: enhanced P-gain for precision, reduced D-gain to prevent overshoot
    elif is_near_upright:
        torque_p = -12.0 * theta_norm  # Increased from 10.0 for stronger correction
        torque_d = -6.0 * av  # Reduced from 8.0 to prevent overshoot
        torque_base = torque_p + torque_d

    # Reduced momentum smoothing to allow faster state response
    momentum_correction = 0.3 * last_action  # Reduced from 0.5
    torque_smoothed = torque_base + momentum_correction

    # Apply saturation
    torque = max(-2.0, min(2.0, torque_smoothed))

    return torque

