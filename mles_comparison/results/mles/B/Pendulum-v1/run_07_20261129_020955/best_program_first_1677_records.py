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

    # Define control zones (tightened for earlier stabilization)
    is_near_upright = abs(theta_norm) < 0.1
    is_reversing = (theta_norm > 0 and av < 0) or (theta_norm < 0 and av > 0)
    is_far_from_upright = abs(theta_norm) > 1.3
    is_leaning_away = (theta_norm > 0 and av > 0) or (theta_norm < 0 and av < 0)

    # Fuzzy weights (adjusted for better sensitivity and damping)
    velocity_weight = max(0.0, min(1.0, abs(av) / 8.0))  # Slightly reduced saturation for more damping at high velocities
    position_weight = max(0.0, min(1.0, 1.0 - abs(theta_norm) / math.pi))
    position_weight = position_weight * (0.7 if is_far_from_upright else 1.0)  # Slightly increased influence during swing-up

    # Base torque
    torque_base = 0.0

    # Far from upright and moving away: use velocity-directed torque for energy build-up (reduced magnitude)
    if is_far_from_upright and is_leaning_away:
        if abs(av) > 0.1:
            torque_base = 0.4 * (av / abs(av))
        else:
            torque_base = 0.4 * (1.0 if theta_norm > 0 else -1.0)

    # Far and reversing: apply counter-torque to arrest motion (reduced magnitude)
    elif is_far_from_upright and is_reversing:
        if abs(theta_norm) > 0.1:
            torque_base = -0.6 * (theta_norm / abs(theta_norm))
        else:
            torque_base = -0.6 * (1.0 if theta_norm > 0 else -1.0)

    # Moderate swing: increased damping for smoother swing-up
    elif abs(theta_norm) >= 0.1 and abs(theta_norm) < 1.3:
        torque_p = -3.5 * theta_norm * position_weight
        torque_d = -2.0 * av * velocity_weight
        torque_base = torque_p + torque_d

    # Near upright: enhanced damping for smooth stabilization
    elif is_near_upright:
        torque_p = -10.0 * theta_norm
        torque_d = -5.0 * av  # Increased damping to reduce oscillations
        torque_base = torque_p + torque_d

    # Stronger momentum smoothing (increased for less chattering)
    momentum_correction = 0.7 * last_action
    torque_smoothed = torque_base + momentum_correction

    # Apply saturation
    torque = max(-2.0, min(2.0, torque_smoothed))

    return torque

