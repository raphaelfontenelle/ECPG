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

    # Phase detection using energy and angle
    if energy > 0.95 and theta_abs > math.pi / 1.7:
        phase = 0  # Swing-up
    elif energy > 0.3 and theta_abs > math.pi / 12:
        phase = 1  # Transition
    else:
        phase = 2  # Stabilization

    # Base PID gains for each phase
    if phase == 0:
        kp = 0.0
        kd = 0.0
        ff = 6.0
        damp = 0.3
        alpha = 1.0
        beta = 0.1
    elif phase == 1:
        kp = 7.0
        kd = 4.0
        ff = 0.0
        damp = 0.2
        alpha = 1.0
        beta = 0.05
    else:  # Stabilization
        kp = 9.0
        kd = 6.0
        ff = 0.0
        damp = 0.1
        alpha = 1.0
        beta = 0.02

    # Adaptive gain modulation based on energy and momentum
    gain_factor = 1.0 + 0.1 * energy + 0.05 * abs(av) + 0.02 * abs(momentum)
    if phase == 2:
        gain_factor *= 1.2
    gain_factor = min(2.0, gain_factor)

    # Predictive angular acceleration
    g = 9.81
    L = 1.0
    alpha_pred = (g / L) * sin_theta

    # Trajectory-based control using simplified optimal control
    torque = 0.0

    if phase == 0:
        # Feedforward control with momentum and energy-aware scaling
        ff_term = ff * math.copysign(1.0, av) * (1.0 + 0.6 * sin_theta * sin_theta)
        energy_term = 0.5 * (1 - cos_theta) if (1 - cos_theta) > 0.1 else 0.0
        damping = damp * av
        torque = ff_term + energy_term - damping
        torque *= gain_factor
        # Predictive term
        torque += 0.2 * alpha_pred * (1.0 + 0.05 * abs(av))
    elif phase == 1:
        # Stabilization with trajectory shaping and memory-aware feedback
        stab_comp = -kp * theta - kd * av
        energy_comp = 3.5 * math.copysign(1.0, av) * (1.0 + 0.4 * sin_theta * sin_theta)
        torque = 0.3 * stab_comp + 0.7 * energy_comp
        torque -= damp * av
        torque += 0.1 * av * (1 - cos_theta)
        torque *= gain_factor
        torque += 0.1 * alpha_pred * (1.0 + 0.02 * abs(av))
        # Memory-aware correction
        torque += 0.2 * last_action
    else:  # Stabilization
        # Robust stabilization with memory and predictive term
        torque = -kp * theta - kd * av
        torque += 0.3 * last_action
        torque -= damp * av
        torque *= gain_factor
        torque += 0.05 * av * (1 - cos_theta)
        torque += 0.05 * alpha_pred * (1.0 + 0.01 * abs(av))

    # Soft saturation with dynamic scaling
    torque = 2.0 * math.tanh(torque / 2.0) * (1.0 + 0.08 * abs(av))

    # Adaptive hysteresis
    hysteresis_threshold = 0.01 + 0.003 * abs(av) + 0.0005 * abs(torque)
    if abs(torque) < hysteresis_threshold and abs(last_action) < hysteresis_threshold:
        torque = 0.0

    # Final clamping
    torque = max(-2.0, min(2.0, torque))

    return torque

