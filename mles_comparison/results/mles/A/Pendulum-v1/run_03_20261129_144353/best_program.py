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
    import numpy as np

    # Normalize angle to [-pi, pi]
    theta = math.atan2(y, x)
    if theta > math.pi:
        theta -= 2 * math.pi
    elif theta < -math.pi:
        theta += 2 * math.pi

    # State variables
    cos_theta = x
    sin_theta = y
    angular_velocity = av

    # Energy-based state representation
    energy = -cos_theta  # Potential energy (negative for energy gain)
    velocity = abs(angular_velocity)

    # Predictive energy gain estimator (simplified model)
    predicted_energy_gain = angular_velocity * sin_theta  # Energy change due to torque

    # Dynamic gain modulation (optimized for faster swing-up)
    gain_factor = 12.0 + 7.0 * velocity + 2.0 * energy
    energy_gain_modulator = max(0.1, min(5.0, 5.0 + 2.0 * predicted_energy_gain))

    # Swing-up torque: energy-driven
    if abs(theta) > 0.5:  # Not near upright
        swing_up_torque = gain_factor * energy_gain_modulator * angular_velocity
    else:
        # Stabilization: PD-like control with energy-aware damping
        k_p = 25.0 + 10.0 * (1 - abs(cos_theta))
        k_d = 6.0 + 5.0 * velocity
        swing_up_torque = -k_p * theta - k_d * angular_velocity

    # Feedforward term for dynamic stability (optimized)
    feedforward = 1.2 * sin_theta * angular_velocity ** 2
    torque = swing_up_torque + feedforward

    # Adaptive smoothing with memory (reduced)
    memory_factor = 0.0003 + 0.0001 * velocity
    torque = (1 - memory_factor) * torque + memory_factor * last_action

    # Saturation
    torque = max(-2.0, min(2.0, torque))

    # Hysteresis to avoid chattering (slightly increased)
    if abs(torque) < 0.003:
        torque = 0.0

    return torque

