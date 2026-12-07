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

    # State variables
    theta = math.atan2(y, x)
    theta_mag = abs(theta)
    cos_theta = x
    sin_theta = y

    # Energy computation
    energy = 0.5 * av * av + 9.8 * (1.0 - cos_theta)

    # State estimation with simple Kalman-like correction
    if 'prev_theta' not in choose_action.__dict__:
        choose_action.prev_theta = theta
        choose_action.prev_av = av
        choose_action.predicted_theta = theta
        choose_action.predicted_av = av
    else:
        # Simple prediction step
        choose_action.predicted_theta = choose_action.prev_theta + choose_action.prev_av * 0.1
        choose_action.predicted_av = choose_action.prev_av

    # Predicted state
    predicted_theta = choose_action.predicted_theta
    predicted_theta_mag = abs(predicted_theta)

    # Dynamic switching threshold with smooth transition
    if 'switch_threshold' not in choose_action.__dict__:
        choose_action.switch_threshold = 0.7
    else:
        if theta_mag > choose_action.switch_threshold and theta_mag < 0.7:
            pass  # Maintain current mode
        elif theta_mag < 0.6:
            choose_action.switch_threshold = 0.7
        else:
            choose_action.switch_threshold = 0.65

    # Swing-up phase: Energy shaping with predictive torque
    if theta_mag > choose_action.switch_threshold:
        # Energy shaping controller
        gain = 3.5 + 1.5 * (1.0 - theta_mag)
        torque = gain * av * (1.0 - cos_theta) + 0.5 * av * av * sin_theta
        torque = max(-2.0, min(2.0, torque))
    else:
        # Stabilization phase: Enhanced PID with adaptive gains
        error = -theta
        error_rate = -av

        # Adaptive PID gains
        kp = 28.0 + 6.0 * (1.0 - theta_mag) + 0.2 * av * av
        kd = 6.0 + 0.8 * abs(av) + 0.15 * abs(error)

        # Desired angular acceleration
        desired_acc = kp * error + kd * error_rate

        # Inertia estimation with dynamic correction
        inertia = 1.0 + 0.25 * (1.0 - cos_theta)
        inertia = max(0.6, min(1.6, inertia))

        # Compute torque
        torque = desired_acc * inertia

        # Feedforward with predictive correction
        feedforward = 0.7 * av + 0.3 * error + 0.1 * (predicted_theta - theta)
        torque += feedforward

        # Anti-windup and equilibrium detection
        if theta_mag < 0.005 and abs(av) < 0.005:
            torque = 0.0

        # Saturation
        torque = max(-2.0, min(2.0, torque))

    # Update state for next step
    choose_action.prev_theta = theta
    choose_action.prev_av = av

    return torque

