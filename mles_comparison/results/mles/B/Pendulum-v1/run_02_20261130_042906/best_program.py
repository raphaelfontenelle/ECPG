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
    # Normalize theta to [-π, π]
    while theta > math.pi:
        theta -= 2 * math.pi
    while theta < -math.pi:
        theta += 2 * math.pi

    # Compute potential and kinetic energy
    potential_energy = 1.0 - x  # 1 - cos(theta)
    kinetic_energy = 0.5 * av * av
    total_energy = potential_energy + kinetic_energy

    # Compute angular velocity sign and magnitude for phase detection
    av_mag = abs(av)
    av_dir = 1.0 if av > 0 else -1.0
    theta_rad = abs(theta)

    # --- Phase 1: Swing-up via Potential-Based Gradient Ascent ---
    # Define a swing-up potential: encourages increasing potential energy
    swing_up_potential = potential_energy
    # Gradient ascent on potential (multiplied by sin(theta) to align direction)
    swing_up_torque = 3.0 * math.sin(theta) * (1.0 - math.cos(theta_rad))  # Adjusted gain for stability

    # --- Phase 2: Stabilization via Lyapunov Function ---
    # Define Lyapunov function: V = 0.5 * theta^2 + 0.5 * av^2
    # Derivative: dV/dt = theta * av + av * dv/dt
    # For stabilization, we want dV/dt < 0 → torque should be -k1*theta - k2*av
    k_p_stab = 20.0  # Proportional gain for upright stabilization
    k_d_stab = 6.0   # Derivative gain (damping)
    k_i_stab = 0.05  # Small integral term

    # Approximate integral term (assuming dt = 0.02s)
    integral_error = theta * 0.02  # crude approximation

    stab_torque = -k_p_stab * theta - k_d_stab * av - k_i_stab * integral_error

    # --- Phase Switching: Smooth Blending Based on Velocity and Proximity ---
    # High velocity → favor swing-up; low velocity near upright → favor stabilization
    # Use exponential decay in velocity to weight stabilization phase
    velocity_weight = 1.0 / (1.0 + math.exp(-10.0 * (av_mag - 2.0)))  # Sigmoid decay at ~av=2.0
    angle_weight = 1.0 / (1.0 + math.exp(8.0 * theta_rad))  # Sigmoid near upright

    # Combine weights: stabilization is favored when both angle is small AND velocity is small
    blend_factor = angle_weight * velocity_weight

    # If near upright and slowing down, force full stabilization
    if theta_rad < 0.3 and av_mag < 1.5:
        blend_factor = 1.0
    # If approaching upright with sufficient energy, also force stabilization
    elif total_energy > 0.5 and ((theta > 0 and av < 0) or (theta < 0 and av > 0)):
        blend_factor = 1.0

    # --- Apply Blending ---
    torque = swing_up_torque * (1.0 - blend_factor) + stab_torque * blend_factor

    # Clamp torque to [-2.0, 2.0]
    torque = max(-2.0, min(2.0, torque))

    return torque

