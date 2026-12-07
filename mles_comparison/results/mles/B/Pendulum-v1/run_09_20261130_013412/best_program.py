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
    gravity = 9.8

    # Constants - optimized for faster swing-up and smoother stabilization
    swing_up_gain_base = 15.0
    swing_up_gain_max = 40.0
    damping_gain_base = 0.5  # low damping during swing-up
    damping_gain_max = 3.0  # high damping near upright
    stabilization_gain_kp = 40.0
    stabilization_gain_kd = 20.0
    bias_gain = 2.0
    smoothing_factor = 0.5  # increased smoothing to eliminate torque jerks

    # Normalize angle and velocity
    angle_norm = abs(theta)
    velocity_norm = abs(av)

    # Compute adaptive gain factor: inversely proportional to angle_norm (higher when further away)
    # Use a function that decays from 1.0 (at angle_norm = 0) to 0.2 (at angle_norm = π) via cos or exponential
    # But since we want higher gain when farther, we use: gain_factor = 0.8 + 0.2 * exp(-angle_norm / (π/2))
    # Alternatively, a simple linear inverse with clamping: 1.0 - angle_norm/(π) for angle_norm < π
    if angle_norm > math.pi:
        angle_norm = math.pi  # cap to π to avoid issues
    gain_factor = 1.0 - angle_norm / math.pi  # 1.0 when at 0°, 0.0 when at 180°
    gain_factor = max(0.2, min(1.0, gain_factor))  # clamp to [0.2, 1.0]

    # Adaptive swing-up gain: higher when farther away
    swing_up_gain = swing_up_gain_base + gain_factor * (swing_up_gain_max - swing_up_gain_base)

    # Adaptive damping gain: higher when closer to upright
    damping_gain = damping_gain_base + (1.0 - gain_factor) * (damping_gain_max - damping_gain_base)

    # Compute gravity compensation torque
    gravity_torque = -gravity * math.sin(theta)

    # Compute swing-up torque
    swing_up_torque = gravity_torque + swing_up_gain * math.sin(theta) + damping_gain * av

    # Compute stabilization torque (activated earlier: when < 0.6 rad)
    if angle_norm < 0.6:
        stabilization_torque = -stabilization_gain_kp * theta - stabilization_gain_kd * av
        # Add bias term to improve stability near upright
        if angle_norm < 0.2:
            stabilization_torque += bias_gain * math.sin(theta) * (1.0 - math.cos(angle_norm))
        torque = stabilization_torque
    else:
        torque = swing_up_torque

    # Add extra damping if near upright and velocity is high to prevent overshoot
    if angle_norm < 0.4 and velocity_norm > 0.3:
        torque += 1.5 * av * math.sin(theta)

    # Smooth torque aggressively to eliminate jerks
    torque = torque * (1 - smoothing_factor) + last_action * smoothing_factor

    # Clamp torque within [-2.0, 2.0]
    torque = max(-2.0, min(2.0, torque))

    return torque

