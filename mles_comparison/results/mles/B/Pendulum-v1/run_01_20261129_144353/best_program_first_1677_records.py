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

    # Compute angle and angular velocity
    theta = math.atan2(y, x)
    while theta > math.pi:
        theta -= 2 * math.pi
    while theta < -math.pi:
        theta += 2 * math.pi

    # Compute energy (kinetic + potential) relative to upright
    energy = 0.5 * av * av - math.cos(theta)

    # Define phase thresholds with improved logic
    upright_threshold = 0.4          # ±23.0 degrees — engage stabilization earlier
    braking_threshold = 0.8          # ±46.0 degrees — start braking earlier
    swing_threshold = 0.7            # ±40.0 degrees — initiate swing-up earlier

    # Project into swing-up manifold with velocity weighting
    s = math.sin(theta) + 0.1 * av

    # Phase 1: Early swing-up (low energy, far from upright)
    if energy < -0.5 and abs(theta) > swing_threshold:
        # Slightly more aggressive energy build, conservative
        torque = 1.2 * math.sin(theta) + 0.2 * av * math.copysign(1.0, -theta)
        torque = max(-1.8, min(1.8, torque))

    # Phase 2: Mid-swing (building momentum toward upright)
    elif energy >= -0.5 and energy < -0.35 and abs(theta) > braking_threshold:
        # Increased swing-up force with reduced destabilizing velocity term
        if av > 0:
            torque = 2.0 * math.sin(theta) - 0.3 * av
        else:
            torque = 2.0 * math.sin(theta) + 0.3 * av
        torque = max(-2.0, min(2.0, torque))

    # Phase 3: Braking zone (damping near upright)
    elif abs(theta) <= braking_threshold and energy > 0.0:
        # Stronger damping with higher velocity-dependent gain
        k_d = 4.5 * abs(av)
        torque = -1.0 * math.sin(theta) - k_d * av
        torque = max(-2.0, min(2.0, torque))

    # Phase 4: Stabilization (near upright)
    elif abs(theta) <= upright_threshold:
        # Higher feedback gains for aggressive settling
        k_p = 80.0
        k_v = 15.0
        torque = -k_p * theta - k_v * av

        # Increased gravity compensation
        torque += 1.5 * math.sin(theta)

        # Stronger damping for high speed
        if abs(av) > 0.5:
            torque -= 2.0 * av
        if abs(av) > 2.0:
            torque -= 3.0 * av  # Extra damping for large swings

        torque = max(-2.0, min(2.0, torque))

    # Phase 5: Transition region (smooth guidance)
    else:
        torque = 2.0 * s
        torque = max(-2.0, min(2.0, torque))

    # Adaptive smoothing based on state for stability
    if abs(av) > 2.0:
        alpha = 0.85
    elif abs(av) > 1.0:
        alpha = 0.9
    elif abs(theta) > 0.8:
        alpha = 0.9
    elif abs(theta) > 0.5:
        alpha = 0.95
    else:
        alpha = 0.6  # More aggressive smoothing near upright for stability

    torque = alpha * torque + (1 - alpha) * last_action

    # Final clamp
    torque = max(-2.0, min(2.0, torque))

    return torque

