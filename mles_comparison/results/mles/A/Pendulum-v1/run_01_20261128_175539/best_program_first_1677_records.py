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

    # Compute angle and related quantities
    theta = math.atan2(y, x)
    theta_abs = abs(theta)
    energy = 0.5 * av * av + 1.0 - x  # Total energy

    # Mode selection using a learned-like policy
    if energy < 0.15 and theta_abs > 0.4:
        mode = 'swingup'
    elif energy >= 0.15 and theta_abs < 0.05:
        mode = 'stabilize'
    else:
        mode = 'transition'

    # Swing-up control: Energy-based Lyapunov shaping
    if mode == 'swingup':
        # Target energy for swing-up
        target_energy = 1.4
        energy_error = target_energy - energy
        energy_error_rate = -av * (1.0 - x)  # Rate of change of energy

        # Adaptive gain based on energy
        gain_factor = 1.0 + 0.3 * (1.0 - energy / target_energy)
        torque = gain_factor * (1.5 * energy_error + 0.5 * energy_error_rate)

        # Ensure torque aligns with motion direction
        if y > 0:
            torque = max(0, torque)
        else:
            torque = min(0, torque)

        # Add energy shaping bias
        torque += 0.15 * (1.0 - x) * (1.0 if y > 0 else -1.0)

        # Add damping term
        torque -= 0.4 * av

    # Stabilization control: PD + integral
    elif mode == 'stabilize':
        error = -theta
        error_rate = -av

        # Adaptive gains
        kp = 30.0 + 5.0 * (1.0 - theta_abs / math.pi)
        kd = 12.0 + 3.0 * (1.0 - theta_abs / math.pi)

        torque = kp * error + kd * error_rate

        # Integral term to reduce steady-state error
        torque += 0.12 * theta

        # Add energy-based damping
        torque -= 0.15 * av * (1.0 - x)

    # Transition mode: Smooth blending of swing-up and stabilize
    else:
        blend = 1.0 / (1.0 + math.exp(-10.0 * (theta_abs - 0.15)))

        # Swing-up component
        torque_swingup = 1.5 * (1.0 - x) * av
        if y > 0:
            torque_swingup = max(0, torque_swingup)
        else:
            torque_swingup = min(0, torque_swingup)

        # Stabilization component
        torque_stabilize = 30.0 * (-theta) + 12.0 * (-av)

        # Blend the two
        torque = blend * torque_swingup + (1.0 - blend) * torque_stabilize

        # Add integral term
        torque += 0.10 * theta

    # Apply torque limits
    torque = max(-2.0, min(2.0, torque))

    # Hysteresis to reduce chattering
    hysteresis_threshold = 0.006 + 0.0005 * abs(av) + 0.0002 * abs(theta_abs)
    if abs(torque - last_action) < hysteresis_threshold:
        torque = last_action

    # Add small noise for robustness
    noise = 0.002 * (np.random.random() - 0.5)
    torque += noise

    # Final clamp
    torque = max(-2.0, min(2.0, torque))

    return torque

