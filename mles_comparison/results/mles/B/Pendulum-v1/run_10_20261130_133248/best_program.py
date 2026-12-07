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

    theta = math.atan2(y, x)
    theta = ((theta + math.pi) % (2 * math.pi)) - math.pi

    # Physical constants
    g = 10.0
    L = 1.0

    # Define phase: swing-up, transition, stabilization
    upright_point = (1.0, 0.0)
    current_point = (x, y)

    # Compute radial vector and tangent vector for desired CCW arc
    radial_vec = (x, y)
    tangent_vec = (-y, x)  # CCW tangent direction
    tangent_norm = math.sqrt(tangent_vec[0]**2 + tangent_vec[1]**2)
    if tangent_norm < 1e-6:
        tangent_norm = 1.0
    tangent_unit = (tangent_vec[0] / tangent_norm, tangent_vec[1] / tangent_norm)

    # Angular distance to upright
    distance_to_upright = abs(theta)

    # Lowered stabilization threshold for earlier engagement
    stabilization_threshold = 0.8  # Engage stabilization earlier

    if abs(theta) < stabilization_threshold:
        # Stabilization phase: moderate PD control with smooth damping
        k_p = 40.0  # Moderately strong position control
        k_d = 10.0  # Smoother velocity damping
        torque = -k_p * theta - k_d * av
    else:
        # Swing-up phase: aggressive momentum shaping with no damping
        # 1. Gravity torque
        gravity_torque = -math.sin(theta)

        # 2. Momentum shaping: increased amplification to 3.5 for faster energy build-up
        desired_velocity_dir = tangent_unit[0] * av
        velocity_factor = 1.0 + 3.5 * math.tanh(desired_velocity_dir / 2.0)

        # 3. Trajectory following: increased pull to 5.0 for stronger centripetal force
        radial_distance = 1.0 - math.sqrt(x*x + y*y)
        trajectory_force = 5.0 * radial_distance

        # 4. Stronger continuous directional bias torque proportional to angular error
        bias_torque = 2.0 * theta  # Stronger bias to push toward upright

        # 5. Remove damping term during swing-up to allow free acceleration
        damping_term = 0.0

        # 6. Combine
        torque = gravity_torque * velocity_factor + trajectory_force + bias_torque + damping_term

    # Reduced smoothing weight to 0.3 for faster control response
    torque += 0.3 * last_action

    # Clamp torque
    torque = max(-2.0, min(2.0, torque))

    return torque

