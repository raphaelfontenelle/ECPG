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

    # Compute angle from x, y
    theta = math.atan2(y, x)
    if theta > math.pi:
        theta -= 2 * math.pi
    elif theta < -math.pi:
        theta += 2 * math.pi

    cos_theta = x
    sin_theta = y

    # Determine which region we are in
    # Region 1: Near downward position (swing-up region)
    if abs(theta - math.pi) < 0.5 or abs(theta + math.pi) < 0.5:
        # Apply stronger but controlled torque to swing up
        angle_from_bottom = min(abs(theta - math.pi), abs(theta + math.pi))
        base_torque = 1.2 * (1.0 - angle_from_bottom / 0.5) * sin_theta
        damping_torque = -1.2 * av * cos_theta  # Increased damping for smoother swing-up
        torque = base_torque + damping_torque
        torque += 0.3 * last_action  # Increased momentum continuity

    # Region 2: Intermediate swing-up
    elif abs(theta) > 0.7:  # Outside stabilization zone
        # Apply more aggressive torque to maintain momentum
        torque = 1.5 * sin_theta  # Increased from 1.0
        if abs(av) > 0.5:  # If already moving, add damping
            torque -= 0.6 * av * cos_theta  # Slightly increased damping
        torque += 0.3 * last_action

    # Region 3: Stabilization zone (near upright)
    elif abs(theta) < 0.7:
        p_gain = 10.0
        d_gain = 1.0 + 1.0 * abs(av)  # Reduced base gain and multiplier for less oscillation
        torque = -p_gain * theta - d_gain * av
        # Enhanced gravity compensation
        gravity_comp = 1.0 * sin_theta  # Increased from 0.8
        torque += gravity_comp
        torque += 0.3 * last_action  # Consistent momentum continuity

    # Clamp torque within bounds
    torque = max(-2.0, min(2.0, torque))
    return torque

