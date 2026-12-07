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

    # Persistent variables initialization
    if not hasattr(choose_action, 'phase_classifier'):
        choose_action.phase_classifier = 0  # 0 = swing-up, 1 = stabilize
        choose_action.energy_history = []
        choose_action.theta_history = []
        choose_action.av_history = []
        choose_action.torque_history = []
        choose_action.prev_energy = 0.0
        choose_action.prev_time = 0.0
        choose_action.windup_compensation = 0.0
        choose_action.reward_history = []
        choose_action.tau = 0.0
        choose_action.adaptive_gain = 1.0
        choose_action.state_feedback = [0.0, 0.0, 0.0]
        choose_action.learning_rate = 0.25
        choose_action.stability_margin = 0.02
        choose_action.max_torque = 2.0
        choose_action.min_torque = -2.0
        choose_action.reward_window = 6
        choose_action.history_window = 12
        choose_action.energy_threshold = 0.6
        choose_action.angle_threshold = 0.06
        choose_action.momentum_threshold = 0.01
        choose_action.stability_window = 3
        choose_action.stable_count = 0
        choose_action.transition_counter = 0

    # Normalize theta
    theta = math.atan2(y, x)
    if theta > math.pi:
        theta -= 2 * math.pi
    elif theta < -math.pi:
        theta += 2 * math.pi

    # Compute energy (unit pendulum)
    energy = 0.5 * av * av + (1 - x)

    # Angle from upright (0 radians)
    angle_from_upright = abs(theta)

    # Angular momentum (approximation)
    momentum = av * (1 - x)

    # Update histories
    choose_action.energy_history.append(energy)
    choose_action.theta_history.append(theta)
    choose_action.av_history.append(av)
    choose_action.torque_history.append(last_action)
    choose_action.state_feedback = [x, y, av]

    # Trim history to window size
    if len(choose_action.energy_history) > choose_action.history_window:
        choose_action.energy_history.pop(0)
        choose_action.theta_history.pop(0)
        choose_action.av_history.pop(0)
        choose_action.torque_history.pop(0)

    dt = 0.05
    energy_change = energy - choose_action.prev_energy
    energy_dissipation_rate = energy_change / dt if dt > 0 else 0.0
    choose_action.prev_energy = energy

    # Stability detection using Lyapunov-like criteria
    is_stable = (angle_from_upright < choose_action.stability_margin) and \
                (abs(av) < 0.06) and \
                (abs(momentum) < 0.02)

    # Enhanced phase classifier using multiple criteria
    if len(choose_action.energy_history) >= 5:
        recent_energy = np.array(choose_action.energy_history[-5:])
        energy_trend = np.polyfit(range(len(recent_energy)), recent_energy, 1)[0]
    else:
        energy_trend = 0.0

    # Improved phase decision logic with margin and dynamic thresholds
    swing_up_condition = (energy_dissipation_rate > 0.015 and abs(momentum) > choose_action.momentum_threshold and not is_stable)
    stabilize_condition = (not swing_up_condition and energy > choose_action.energy_threshold and angle_from_upright > choose_action.angle_threshold)

    if swing_up_condition:
        choose_action.phase_classifier = 0
    elif stabilize_condition:
        choose_action.phase_classifier = 1

    # Reinforcement learning-inspired adaptive swing-up controller
    if choose_action.phase_classifier == 0:
        # Compute reward based on energy and momentum
        reward = energy - 0.5 * abs(momentum)
        choose_action.reward_history.append(reward)
        if len(choose_action.reward_history) > choose_action.reward_window:
            choose_action.reward_history.pop(0)

        # Adaptive gain based on recent reward trend
        if len(choose_action.reward_history) >= 3:
            recent_reward = np.array(choose_action.reward_history[-3:])
            reward_trend = np.polyfit(range(len(recent_reward)), recent_reward, 1)[0]
            choose_action.adaptive_gain = max(0.3, min(4.0, 1.0 + 0.7 * reward_trend))

        # Energy shaping controller with adaptive gain
        torque = choose_action.adaptive_gain * (1 - x) * av
        torque = max(choose_action.min_torque, min(choose_action.max_torque, torque))
        return torque

    # Robust nonlinear stabilizer with time-varying gains and adaptive learning
    else:
        # Time-varying gains based on energy and angle
        kp = 12.0 + 0.15 * energy + 0.1 * angle_from_upright
        kd = 3.0 + 0.07 * energy + 0.03 * abs(av)

        # Geometric nonlinear feedback using sin and cos
        desired_torque = -kp * theta - kd * av

        # Anti-windup with dynamic compensation
        windup_compensation = 0.08 * (desired_torque - last_action)
        choose_action.windup_compensation = windup_compensation

        # Smooth blending with last action using sigmoid
        alpha = 1.0 + 0.1 * (1 - x) + 0.04 * energy
        alpha = min(0.98, alpha)

        # Apply smooth transition using sigmoid
        transition_factor = 1.0 / (1.0 + math.exp(-alpha * choose_action.tau))
        choose_action.tau += 0.05

        torque = transition_factor * (desired_torque + windup_compensation) + (1 - transition_factor) * last_action
        torque = max(choose_action.min_torque, min(choose_action.max_torque, torque))
        return torque

