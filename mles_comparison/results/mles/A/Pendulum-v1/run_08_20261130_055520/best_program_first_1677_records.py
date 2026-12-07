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

    # State initialization
    if not hasattr(choose_action, 'initialized'):
        choose_action.theta = 0.0
        choose_action.filtered_error_theta = 0.0
        choose_action.integral_error = 0.0
        choose_action.prev_av = 0.0
        choose_action.initialized = True

    # Normalize angle to [-pi, pi]
    theta = math.atan2(y, x)
    while theta > math.pi:
        theta -= 2 * math.pi
    while theta < -math.pi:
        theta += 2 * math.pi

    choose_action.theta = theta
    cos_theta = x
    sin_theta = y
    potential_energy = -cos_theta
    energy_rate = -av * sin_theta

    # Control parameters (optimized)
    swing_up_threshold = 0.50  # Slightly reduced for faster transition
    stabilize_threshold = 0.02  # Reduced for earlier stabilization
    transition_width = swing_up_threshold - stabilize_threshold
    kp_base = 15.0  # Increased for faster stabilization
    kd_base = 6.0   # Increased for better damping
    ki_base = 1.0   # Increased for stronger integral action
    alpha = 0.3     # Increased for faster filtering

    # Error tracking
    error_theta = -theta
    error_av = -av

    # Low-pass filtered error
    choose_action.filtered_error_theta = alpha * error_theta + (1 - alpha) * choose_action.filtered_error_theta

    # Energy-aware gain scaling (enhanced)
    energy_factor = 1.0 + 1.0 * (1 - cos_theta)  # Stronger gain increase at high energy

    # Switching function using sigmoid with dynamic sensitivity
    energy_gradient = (potential_energy - stabilize_threshold) / transition_width
    blend_factor = 1.0 / (1.0 + math.exp(-25.0 * (energy_gradient - 0.5)))  # Steeper transition

    # Dynamic gain scheduling based on angular velocity (enhanced)
    vel_factor = 1.0 + 0.5 * abs(av)  # More responsive to velocity

    # Control Lyapunov function-based swing-up
    if potential_energy > swing_up_threshold:
        # Energy shaping for swing-up with adaptive gain
        energy_error = potential_energy - swing_up_threshold
        swing_up_torque = 5.0 * (1 if av > 0 else -1) + 2.0 * energy_error

        # Add energy rate compensation with adaptive gain
        if abs(energy_rate) < 0.1:
            swing_up_torque += 1.2 * (swing_up_threshold - potential_energy)

        # Add velocity correction with adaptive gain
        swing_up_torque += 0.6 * av * vel_factor

        torque = swing_up_torque

    elif potential_energy < stabilize_threshold:
        # Adaptive PD with integral term and advanced anti-windup
        kp = kp_base * energy_factor * vel_factor
        kd = kd_base * energy_factor * vel_factor
        ki = ki_base * energy_factor * vel_factor

        # Integral term with dynamic anti-windup using a saturation-based approach
        choose_action.integral_error += error_theta * 0.01  # Integration step

        # Dynamic anti-windup with velocity-dependent limit and energy-aware saturation
        integral_limit = 1.2 + 0.3 * abs(av) + 0.15 * (1 - cos_theta)
        choose_action.integral_error = max(-integral_limit, min(integral_limit, choose_action.integral_error))
        integral_term = ki * choose_action.integral_error

        torque = kp * choose_action.filtered_error_theta + kd * error_av + integral_term

        # Predictive feedforward compensation with energy-aware model
        feedforward = 0.8 * av * (1 - cos_theta) + 0.4 * (1 - cos_theta)**2 + 0.15 * av**2 * (1 - cos_theta)
        torque += feedforward

        # Small angle correction with adaptive gain
        if abs(theta) < 0.1 and abs(av) < 0.1:
            torque += 0.6 * theta * vel_factor

    else:
        # Smooth blend using sigmoid function with enhanced dynamics
        # Swing-up torque
        energy_error = potential_energy - swing_up_threshold
        swing_up_torque = 5.0 * (1 if av > 0 else -1) + 2.0 * energy_error

        # Stabilization torque
        kp = kp_base * energy_factor * vel_factor
        kd = kd_base * energy_factor * vel_factor
        stabilization_torque = kp * choose_action.filtered_error_theta + kd * error_av

        # Blend
        torque = blend_factor * stabilization_torque + (1 - blend_factor) * swing_up_torque

        # Dynamic damping with energy-aware feedback
        damping_coeff = 0.6 + 0.4 * abs(av) + 0.15 * (1 - cos_theta)
        damping = damping_coeff * (torque - last_action)
        torque -= damping

    # Rate limiting with dynamic adjustment based on energy and velocity
    rate_limit = 2.5 + 0.15 * abs(av) + 0.1 * (1 - cos_theta) + 0.04 * abs(av)**2
    if abs(torque - last_action) > rate_limit:
        torque = last_action + rate_limit * (1 if torque > last_action else -1)

    # Torque clamping with dynamic limit based on energy and velocity
    torque_limit = 1.8 + 0.15 * (1 - cos_theta) + 0.04 * abs(av) + 0.015 * abs(av)**2
    torque = max(-torque_limit, min(torque_limit, torque))

    return torque

