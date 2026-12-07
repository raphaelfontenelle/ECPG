
import numpy as np

def choose_action(s: list, last_action: int, s_pre: list) -> int:
    """
    Selects an action for the Lunar Lander to achieve a safe landing at the target location (0, 0).

    Args:
        s (list or np.ndarray): The current state of the lander. Elements:
            s[0] - horizontal position (x)
            s[1] - vertical position (y)
            s[2] - horizontal velocity (v_x)
            s[3] - vertical velocity (v_y)
            s[4] - angle (radians)
            s[5] - angular velocity
            s[6] - 1 if the first leg is in contact with the ground, else 0
            s[7] - 1 if the second leg is in contact with the ground, else 0

        last_action (int): The action taken in the previous step. One of:
            0 - do nothing
            1 - fire left orientation engine
            2 - fire main (upward) engine
            3 - fire right orientation engine

        s_pre (list or np.ndarray): The state of the lander *before* the last action was executed. Elements:
            s_pre[0] - horizontal position (x) before the last action
            s_pre[1] - vertical position (y) before the last action
            s_pre[2] - horizontal velocity (v_x) before the last action
            s_pre[3] - vertical velocity (v_y) before the last action
            s_pre[4] - angle (radians) before the last action
            s_pre[5] - angular velocity before the last action
            s_pre[6] - 1 if the first leg was in contact with the ground before the last action, else 0
            s_pre[7] - 1 if the second leg was in contact with the ground before the last action, else 0

    Returns:
        int: The chosen action for the next step. One of:
            0 - do nothing
            1 - fire left orientation engine
            2 - fire main (upward) engine
            3 - fire right orientation engine
    """
    x, y, vx, vy, angle, angular_vel, leg1_contact, leg2_contact = s

    # If already landed, do nothing
    if leg1_contact == 1 and leg2_contact == 1:
        return 0

    # Physics-based prediction with thrust model
    dt = 0.1
    predicted_x = x + vx * dt
    predicted_y = y + vy * dt
    predicted_angle = angle + angular_vel * dt
    predicted_vy = vy - 0.016  # Standard gravity

    # Compute desired angle based on slope
    dx_pre = x - s_pre[0]
    dy_pre = y - s_pre[1]
    slope = dx_pre / dy_pre if abs(dy_pre) > 1e-5 else 0.0
    desired_angle = -slope * 0.6

    # Angle error
    angle_error = predicted_angle - desired_angle

    # Adaptive weights based on proximity and velocity
    weight_vy = 15.0 + 2.0 * abs(vy)
    weight_angle = 12.0 + 1.0 * abs(angle)
    weight_angular_vel = 10.0 + 1.5 * abs(angular_vel)
    weight_x = 0.2 + 0.03 * abs(x)
    weight_y = 0.2 + 0.03 * abs(y)

    # Normalize cost function
    total_state = abs(vy) + abs(angle) + abs(angular_vel) + abs(x) + abs(y)
    if total_state == 0:
        total_state = 1.0
    cost = (
        abs(predicted_vy) * weight_vy +
        abs(angle_error) * weight_angle +
        abs(angular_vel) * weight_angular_vel +
        abs(x) * weight_x +
        abs(y) * weight_y
    ) / total_state

    # Dynamic thresholds
    safe_vy = max(0.07, 0.11 - y * 0.04)
    safe_angle = max(0.015, 0.03 - y * 0.015)
    safe_angular_vel = max(0.015, 0.03 - y * 0.015)

    # Recovery mode with prioritized stabilization
    if abs(vy) > 1.1 or abs(angle) > 0.55 or abs(angular_vel) > 0.35 or abs(x) > 1.1:
        if abs(angular_vel) > 0.12:
            return 3 if angular_vel > 0 else 1
        elif abs(angle_error) > 0.12:
            return 3 if angle_error > 0 else 1
        elif abs(vy) > 0.55:
            return 2
        else:
            return 0

    # Phase-based control with smooth transitions
    if cost > 30 or abs(vy) > 0.9 or abs(angle) > 0.3 or abs(angular_vel) > 0.25:
        if abs(angular_vel) > 0.1:
            return 3 if angular_vel > 0 else 1
        elif abs(angle_error) > 0.1:
            return 3 if angle_error > 0 else 1
        elif abs(vy) > 0.6:
            return 2
        else:
            return 0
    elif abs(vy) > safe_vy and predicted_y < 0.55:
        return 2
    elif abs(angle_error) > safe_angle:
        return 3 if angle_error > 0 else 1
    elif abs(angular_vel) > safe_angular_vel:
        return 3 if angular_vel > 0 else 1
    elif abs(vy) < safe_vy and abs(y) < 0.08 and abs(angle) < 0.008:
        return 2
    elif abs(x) > 0.08 and y > 0.15:
        return 3 if x > 0 else 1
    else:
        return 0

