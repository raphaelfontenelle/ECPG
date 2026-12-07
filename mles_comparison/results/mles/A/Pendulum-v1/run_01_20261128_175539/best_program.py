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

    # Normalize inputs for policy
    norm_theta = theta / math.pi
    norm_av = av / 8.0
    norm_energy = energy / 2.0  # Assuming max energy ~ 2.0

    # Updated learned policy: refined weights for better energy and angle balance
    def policy_network(theta_n, av_n, energy_n):
        w1 = 2.5  # Emphasis on energy gain
        w2 = 1.2  # Angle influence
        w3 = 1.0  # Angular velocity
        w4 = 0.5  # Position term (1 - x)
        w5 = 0.1  # Angle deviation from vertical

        action = w1 * energy_n + w2 * theta_n + w3 * av_n + w4 * (1.0 - x) + w5 * (1.0 - theta_abs / math.pi)
        return action

    # Policy-based torque selection
    torque = policy_network(norm_theta, norm_av, norm_energy)

    # Apply nonlinearity and scaling
    torque = math.tanh(torque) * 2.0

    # Mode-based refinement
    if energy < 0.1 and theta_abs > 0.3:
        # Swing-up phase
        torque += 0.6 * (1.0 - x) * av  # Slightly increased energy gain
        if y > 0:
            torque = max(0, torque)
        else:
            torque = min(0, torque)
    elif energy >= 0.1 and theta_abs < 0.05:
        # Stabilization phase
        error = -theta
        error_rate = -av
        kp = 35.0 + 4.0 * (1.0 - theta_abs / math.pi)  # Increased proportional gain
        kd = 14.0 + 2.0 * (1.0 - theta_abs / math.pi)  # Increased derivative gain
        torque = kp * error + kd * error_rate
        torque += 0.15 * theta  # Slightly increased integral term
    else:
        # Transition phase
        blend = 1.0 / (1.0 + math.exp(-15.0 * (theta_abs - 0.15)))  # Steeper transition
        torque_swing = 0.6 * (1.0 - x) * av
        if y > 0:
            torque_swing = max(0, torque_swing)
        else:
            torque_swing = min(0, torque_swing)
        torque_stab = 35.0 * (-theta) + 14.0 * (-av)
        torque = blend * torque_swing + (1.0 - blend) * torque_stab
        torque += 0.15 * theta

    # Clamp torque
    torque = max(-2.0, min(2.0, torque))

    # Reduced hysteresis for faster response
    hysteresis_threshold = 0.003 + 0.0003 * abs(av) + 0.00005 * abs(theta_abs)
    if abs(torque - last_action) < hysteresis_threshold:
        torque = last_action

    # Reduced noise for smoother operation
    noise = 0.0005 * (np.random.random() - 0.5)
    torque += noise

    # Final clamp
    torque = max(-2.0, min(2.0, torque))

    return torque

