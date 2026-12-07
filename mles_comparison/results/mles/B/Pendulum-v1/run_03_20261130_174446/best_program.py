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

    theta = math.atan2(y, x)
    while theta > math.pi:
        theta -= 2 * math.pi
    while theta < -math.pi:
        theta += 2 * math.pi

    # System dynamics parameters
    H = 12
    dt = 0.03

    def step(theta_curr, av_curr, torque):
        theta_ddot = -math.sin(theta_curr) + torque
        av_new = av_curr + theta_ddot * dt
        theta_new = theta_curr + av_new * dt
        while theta_new > math.pi:
            theta_new -= 2 * math.pi
        while theta_new < -math.pi:
            theta_new += 2 * math.pi
        return theta_new, av_new

    # Compute energy
    energy = 0.5 * av * av + 1 - math.cos(theta)

    # Smooth progress metric
    angular_error = theta
    angular_error_squared = angular_error * angular_error
    velocity_squared = av * av
    progress = 1.0 / (1.0 + 0.01 * (angular_error_squared + 0.2 * velocity_squared + 0.5 * energy))
    progress = np.clip(progress, 0.0, 1.0)

    # Dynamic weights (adjusted for improved stability and faster convergence)
    cost_weight_theta = 150.0 * (progress**2) + 20.0 * (1 - progress**2)
    cost_weight_av = 0.05 * (progress**0.5) + 0.1 * (1 - progress**0.5)
    momentum_reward_scale = 1.2 * np.exp(-progress * 2.5)  # Reduced decay rate
    jerk_penalty_weight = 1.0 * progress**2  # Increased penalty near upright

    # Reduced bias for less aggressive torque application
    bias = 0.0
    if av > 0.0:
        bias = 0.2 * (1.0 - abs(theta) / (2 * math.pi))
    elif av < 0.0:
        bias = -0.2 * (1.0 - abs(theta) / (2 * math.pi))

    # Use more precise torque sampling
    torque_candidates = np.linspace(-0.8 + bias, 0.8 + bias, 200)
    costs = np.zeros(len(torque_candidates))

    for i, torque in enumerate(torque_candidates):
        cost = 0.0
        theta_curr, av_curr = theta, av
        torque_prev = 0.0
        damping_factor = 0.03 * (1 - progress)  # Increased damping

        for t in range(H):
            theta_ddot = -math.sin(theta_curr) + torque - damping_factor * av_curr
            av_new = av_curr + theta_ddot * dt
            theta_new = theta_curr + av_new * dt
            while theta_new > math.pi:
                theta_new -= 2 * math.pi
            while theta_new < -math.pi:
                theta_new += 2 * math.pi

            angular_error = theta_new
            if abs(angular_error) > math.pi:
                angular_error -= 2 * math.pi * (angular_error / abs(angular_error))
            theta_cost = cost_weight_theta * (angular_error) ** 2

            av_cost = cost_weight_av * (av_new) ** 2

            momentum_benefit = momentum_reward_scale * (av_new * (-theta_new))
            if abs(theta_new) < 1e-6:
                momentum_benefit = 0.0

            torque_change = torque - torque_prev
            jerk_penalty = jerk_penalty_weight * torque_change ** 2

            cost += theta_cost + av_cost - momentum_benefit + jerk_penalty
            torque_prev = torque
            theta_curr, av_curr = theta_new, av_new

        costs[i] = cost

    # Quadratic interpolation for optimal torque
    min_idx = np.argmin(costs)
    if min_idx == 0:
        best_torque = torque_candidates[min_idx]
    elif min_idx == len(torque_candidates) - 1:
        best_torque = torque_candidates[min_idx]
    else:
        a = (costs[min_idx+1] - costs[min_idx-1]) / (2 * (torque_candidates[min_idx+1] - torque_candidates[min_idx-1]))
        b = (costs[min_idx+1] - costs[min_idx]) / (torque_candidates[min_idx+1] - torque_candidates[min_idx]) - a * (torque_candidates[min_idx+1] + torque_candidates[min_idx])
        x_opt = -b / (2 * a)
        best_torque = np.clip(x_opt, torque_candidates[min_idx-1], torque_candidates[min_idx+1])

    # Smoother Hermite blending with more emphasis on current action
    alpha = 0.05 + 0.95 * progress
    dp0 = 0.5 * (best_torque - last_action)
    dp1 = 0.5 * (best_torque - last_action)
    t = alpha
    torque_smooth = (2 * t**3 - 3 * t**2 + 1) * last_action + (t**3 - 2 * t**2 + t) * dp0 + (-2 * t**3 + 3 * t**2) * best_torque + (t**3 - t**2) * dp1

    # Clamp torque
    torque_final = np.clip(torque_smooth, -2.0, 2.0)

    return torque_final

