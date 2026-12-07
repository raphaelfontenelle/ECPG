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

    # Normalize angle
    theta = math.atan2(y, x)
    if theta > math.pi:
        theta -= 2 * math.pi
    elif theta < -math.pi:
        theta += 2 * math.pi

    cos_theta = x
    sin_theta = y
    theta_abs = abs(theta)
    energy = 0.5 * av * av + (1 - cos_theta)
    momentum = av * (1 - cos_theta)

    # Improved phase detection using a learned-like heuristic
    if energy > 0.9 and theta_abs > math.pi / 1.6:
        phase = 0  # Swing-up
    elif energy > 0.25 and theta_abs > math.pi / 10:
        phase = 1  # Transition
    else:
        phase = 2  # Stabilization

    # Adaptive gain scheduling with memory and system state
    if phase == 0:
        kp = 1.0 + 0.5 * energy
        kd = 0.3 + 0.1 * abs(av)
        ff = 15.0 + 5.0 * (1 - cos_theta)
        damp = 0.3 + 0.05 * abs(av)
        alpha = 1.0
        beta = 0.1
        gamma = 0.0
    elif phase == 1:
        kp = 8.0 + 0.2 * abs(av)
        kd = 5.0 + 0.1 * abs(av)
        ff = 0.0
        damp = 0.2 + 0.02 * abs(av)
        alpha = 1.0
        beta = 0.05
        gamma = 0.2
    else:  # Stabilization
        kp = 15.0 + 0.5 * abs(av)
        kd = 10.0 + 0.3 * abs(av)
        ff = 0.0
        damp = 0.1 + 0.01 * abs(av)
        alpha = 1.0
        beta = 0.02
        gamma = 0.3

    # Dynamic gain modulation
    gain_factor = 1.0 + 0.1 * energy + 0.05 * abs(av) + 0.03 * abs(momentum)
    if phase == 2:
        gain_factor *= 1.3
    gain_factor = min(3.0, gain_factor)

    # Predictive term using dynamics model
    g = 9.81
    L = 1.0
    alpha_pred = (g / L) * sin_theta

    # Control law with adaptive and predictive components
    torque = 0.0

    if phase == 0:
        # Energy accumulation with predictive feedforward
        ff_term = ff * math.copysign(1.0, av) * (1.0 + 0.7 * sin_theta * sin_theta)
        energy_term = 1.0 * (1 - cos_theta) if (1 - cos_theta) > 0.1 else 0.0
        damping = damp * av
        torque = ff_term + energy_term - damping
        torque *= gain_factor
        torque += 0.4 * alpha_pred * (1.0 + 0.05 * abs(av))
    elif phase == 1:
        # Trajectory tracking with memory and predictive terms
        stab_comp = -kp * theta - kd * av
        energy_comp = 4.0 * math.copysign(1.0, av) * (1.0 + 0.5 * sin_theta * sin_theta)
        torque = 0.2 * stab_comp + 0.8 * energy_comp
        torque -= damp * av
        torque += 0.15 * av * (1 - cos_theta)
        torque *= gain_factor
        torque += 0.25 * alpha_pred * (1.0 + 0.03 * abs(av))
        torque += 0.2 * last_action
    else:  # Stabilization
        torque = -kp * theta - kd * av
        torque += 0.3 * last_action
        torque -= damp * av
        torque *= gain_factor
        torque += 0.1 * av * (1 - cos_theta)
        torque += 0.15 * alpha_pred * (1.0 + 0.02 * abs(av))

    # Soft saturation with adaptive scaling
    torque = 2.0 * math.tanh(torque / 2.0) * (1.0 + 0.1 * abs(av))

    # Improved hysteresis with adaptive threshold
    hysteresis_threshold = 0.005 + 0.002 * abs(av) + 0.0003 * abs(torque)
    if abs(torque) < hysteresis_threshold and abs(last_action) < hysteresis_threshold:
        torque = 0.0

    # Final clamping
    torque = max(-2.0, min(2.0, torque))

    return torque

