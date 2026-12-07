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

    # Normalize angle
    theta = math.atan2(y, x)
    if theta > math.pi:
        theta -= 2 * math.pi
    elif theta < -math.pi:
        theta += 2 * math.pi

    g = 9.8
    L = 1.0
    m = 1.0
    max_torque = 2.0

    # Compute energy
    current_energy = 0.5 * m * (L * av)**2 + m * g * L * (1 - math.cos(theta))
    target_energy = m * g * L

    # Compute dE/dt (energy rate of change)
    dE_dt = m * (L * av)**2 * av + m * g * L * math.sin(theta) * av

    # Define regions with tighter stabilization threshold
    bottom_region = abs(theta) > 1.3
    transition_region = abs(theta) >= 0.5 and abs(theta) <= 1.3
    # Adaptive stabilization threshold: reduce as velocity decreases
    if abs(av) > 2.0:
        upright_threshold = 0.6
    elif abs(av) > 0.5:
        upright_threshold = 0.4
    else:
        upright_threshold = 0.2
    upright_region = abs(theta) < upright_threshold

    torque = 0.0

    if bottom_region:
        # Apply full torque in direction of theta
        torque_dir = math.copysign(1.0, theta)
        torque = max_torque * torque_dir

        # Braking if velocity opposes motion and is significant
        if math.copysign(1.0, av) != torque_dir and abs(av) > 0.5:
            torque = -0.2 * torque_dir

    elif transition_region:
        # Compute energy deficit
        energy_deficit = target_energy - current_energy

        # Sigmoidal boost: smoother near top
        boost_factor = 1.0 + 0.3 * math.tanh(theta / 0.1)  # Reduced boost, faster decay
        energy_torque = 0.5 * energy_deficit * math.copysign(1.0, theta) * boost_factor / (m * g * L)

        # Damping: quadratic in velocity, with position scaling
        damping_gain = 0.4 * (1.3 - abs(theta)) * (1.0 + 0.5 * abs(av))  # Reduced gain
        damping_torque = -damping_gain * av

        # Stronger braking based on energy rate: earlier and stronger
        if dE_dt > 0.3 * target_energy:
            brake_torque = -0.5 * math.copysign(1.0, theta)
            energy_torque += brake_torque

        torque = energy_torque + damping_torque
        torque = max(-max_torque, min(max_torque, torque))

    else:  # upright_region
        # PD controller with lower gains
        k_p = 10.0
        k_v = 6.0
        torque = -k_p * theta - k_v * av

        # Add small bias to counteract gravity drift
        torque += 0.05 * theta

        torque = max(-max_torque, min(max_torque, torque))

    # Adaptive smoothing: less during swing, more during stabilization
    if upright_region:
        smoothing_factor = 0.85
    else:
        smoothing_factor = 0.7

    torque = smoothing_factor * torque + (1 - smoothing_factor) * last_action

    # Final clamp
    torque = max(-max_torque, min(max_torque, torque))

    return torque

