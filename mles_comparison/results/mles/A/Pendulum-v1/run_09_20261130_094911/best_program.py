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

    # Phase-space variables
    sin_theta = y
    cos_theta = x
    angular_velocity = av

    # Energy-based state estimation
    kinetic_energy = 0.5 * angular_velocity ** 2
    potential_energy = -cos_theta
    total_energy = kinetic_energy + potential_energy

    # Distance from upright (normalized)
    distance_from_upright = abs(1.0 - abs(cos_theta)) + abs(sin_theta)

    # Reward-based proximity metric
    reward = total_energy - 0.1 * (abs(theta) + abs(angular_velocity))
    reward = max(-1.0, min(1.0, reward))  # Normalize reward

    # Smooth switching using sigmoid with dynamic threshold
    switch_point = 0.3 * (1.0 - reward) + 0.1
    switching = 1.0 / (1.0 + math.exp(-20.0 * (distance_from_upright - switch_point)))

    # Swing-up control using energy shaping and gradient-based potential
    potential_gradient = -sin_theta
    potential_hessian = -cos_theta

    # Adaptive gains using smooth reward-based modulation
    Kp_swing = 40.0 * (1.0 + 3.0 * (1.0 - distance_from_upright)) * (1.0 + 2.0 * reward)
    Kd_swing = 15.0 * (1.0 + 2.0 * (1.0 - distance_from_upright)) * (1.0 + reward)

    torque_swing = Kp_swing * potential_gradient + Kd_swing * potential_hessian * angular_velocity

    # Momentum compensation using a smooth function
    momentum_comp = 0.5 * angular_velocity * (1.0 - abs(cos_theta))
    torque_swing += momentum_comp

    # Stabilization using adaptive PD control with feedback linearization
    error = theta
    error_dot = angular_velocity

    # Gain modulation based on proximity and reward with smooth transition
    Kp_stab = 20.0 * (1.0 - distance_from_upright) * (1.0 + 0.5 * reward)
    Kd_stab = 10.0 * (1.0 - distance_from_upright) * (1.0 + 0.3 * reward)

    torque_stab = -Kp_stab * error - Kd_stab * error_dot

    # Add learned feedback term with exponential smoothing
    learned_term = 0.2 * last_action * (1.0 - abs(cos_theta))
    torque_stab += learned_term

    # Combine swing-up and stabilization with smooth transition
    torque = switching * torque_swing + (1.0 - switching) * torque_stab

    # Fine-tune near equilibrium with smooth decay
    if abs(theta) < 0.01 and abs(angular_velocity) < 0.02:
        torque *= max(0.0, 1.0 - 50.0 * (abs(theta) + abs(angular_velocity)))

    # Saturation
    torque = max(-2.0, min(2.0, torque))

    return torque

