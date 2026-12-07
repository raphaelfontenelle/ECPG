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

    # Compute angle and energies
    theta = math.atan2(y, x)
    potential_energy = 1 - x  # normalized potential energy
    kinetic_energy = 0.5 * av * av
    total_energy = kinetic_energy + potential_energy

    # Normalized angular momentum-like term
    momentum = av * (1 - x)

    # Energy ratio for switching
    energy_ratio = kinetic_energy / (total_energy + 1e-6)
    switch_time = 1.0 / (1.0 + math.exp(-15.0 * (energy_ratio - 0.5)))  # Steeper transition

    # State-dependent gains for stabilization
    error = -theta
    error_abs = abs(error)
    
    # Gain scheduling with smooth transitions
    kp = 6.0 * (1 - error_abs) + 2.0
    kd = 2.0 * (1 - error_abs) + 0.5
    ki = 0.4 * (1 - error_abs) + 0.1

    # Lyapunov-based stabilization
    torque = kp * error - kd * av

    # Integral term with anti-windup
    integral_term = ki * error
    torque += integral_term

    # Anti-windup saturation for integral term
    integral_sat = max(-1.0, min(1.0, integral_term))
    torque += integral_sat

    # Energy pumping phase (early swing-up)
    if switch_time < 0.7:  # Early transition
        # Energy shaping using momentum and energy pumping
        energy_pump = 3.0 * (1 - x) * av
        damping = 0.3 * momentum * (1 - abs(x))
        torque = energy_pump - damping
        # Ensure torque is not too aggressive
        torque = max(-2.0, min(2.0, torque))

    # Final torque clamping
    torque = max(-2.0, min(2.0, torque))

    # Smooth hysteresis with momentum influence
    hysteresis_threshold = 0.005 * (1 - abs(x)) + 0.002 + 0.001 * abs(momentum)
    if abs(torque - last_action) < hysteresis_threshold:
        torque = last_action * 0.95

    return torque

