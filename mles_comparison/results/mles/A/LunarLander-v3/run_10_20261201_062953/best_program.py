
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
    x_pre, y_pre, vx_pre, vy_pre, angle_pre, angular_vel_pre, leg1_contact_pre, leg2_contact_pre = s_pre

    # Already landed
    if leg1_contact == 1 and leg2_contact == 1:
        # Maintain upright orientation
        if abs(angle) > 0.003:
            return 3 if angle > 0 else 1  # Rotate toward upright
        elif abs(angular_vel) > 0.003:
            return 3 if angular_vel > 0 else 1  # Counter-rotate
        else:
            return 0  # Stable

    # Determine descent phase based on vertical position and speed
    if y < 0.5 and abs(vy) < 0.25:
        phase = "final_approach"
    elif y < 0.9 and abs(vy) > 0.25:
        phase = "critical_descent"
    else:
        phase = "normal_descent"

    # Compute stability metrics
    angle_error = abs(angle)
    angular_vel_error = abs(angular_vel)
    vertical_speed_error = abs(vy)
    horizontal_error = abs(x)

    # Adaptive weights based on descent phase
    if phase == "final_approach":
        weights = [20, 15, 25, 1]  # [angle, angular_vel, vertical_speed, horizontal]
    elif phase == "critical_descent":
        weights = [18, 15, 20, 0.5]
    else:  # normal_descent
        weights = [12, 10, 10, 2]

    # Compute weighted stability score
    stability_score = (angle_error * weights[0] +
                       angular_vel_error * weights[1] +
                       vertical_speed_error * weights[2] +
                       horizontal_error * weights[3])

    # Detect instability trends
    vy_change = vy - vy_pre
    is_accelerating_down = vy_change > 0.005 and vy > 0.1

    # Priority-driven decision logic
    # 1. Emergency deceleration in critical descent
    if phase == "critical_descent" and (abs(vy) > 0.25 or is_accelerating_down):
        return 2  # Fire main engine

    # 2. Final approach stabilization
    if phase == "final_approach":
        if abs(vy) > 0.12:
            return 2  # Slow down
        elif abs(angle) > 0.003:
            return 3 if angle > 0 else 1  # Align orientation
        elif abs(angular_vel) > 0.003:
            return 3 if angular_vel > 0 else 1  # Counter-rotate
        else:
            return 0  # Maintain stable descent

    # 3. General instability handling
    if stability_score > 6.0:
        if abs(angle) > 0.003:
            return 3 if angle > 0 else 1  # Align orientation
        elif abs(angular_vel) > 0.003:
            return 3 if angular_vel > 0 else 1  # Counter-rotate
        elif abs(vy) > 0.12:
            return 2  # Slow down
        else:
            return 0  # No immediate action

    # 4. Normal descent control
    if abs(x) > 0.06:
        return 3 if x > 0 else 1  # Correct horizontal position
    elif abs(angle) > 0.002:
        return 3 if angle > 0 else 1  # Align orientation
    elif abs(angular_vel) > 0.002:
        return 3 if angular_vel > 0 else 1  # Counter-rotate
    elif abs(vy) > 0.12:
        return 2  # Slow down
    else:
        return 0  # Do nothing

    return 0  # Fallback

