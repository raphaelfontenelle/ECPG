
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

    # Check if already landed
    if leg1_contact == 1 and leg2_contact == 1:
        # Maintain upright position if not already upright
        if abs(angle) > 0.01:
            if angle > 0:
                return 3  # Fire right engine to rotate left
            else:
                return 1  # Fire left engine to rotate right
        elif abs(angular_vel) > 0.01:
            if angular_vel > 0:
                return 3  # Fire right engine to slow rotation
            else:
                return 1  # Fire left engine to slow rotation
        else:
            return 0  # Do nothing

    # Determine descent phase
    if y < 0.6 and abs(vy) < 0.3:
        phase = "final_approach"
    elif y < 1.0 and abs(vy) > 0.3:
        phase = "critical_descent"
    else:
        phase = "normal_descent"

    # Calculate stability margins
    angle_margin = abs(angle)
    angular_vel_margin = abs(angular_vel)
    vertical_speed_margin = abs(vy)
    horizontal_position_margin = abs(x)

    # Dynamic weights based on phase (more emphasis on vertical stabilization)
    if phase == "final_approach":
        angle_weight = 18
        angular_vel_weight = 12
        vertical_speed_weight = 10
        horizontal_weight = 1
    elif phase == "critical_descent":
        angle_weight = 15
        angular_vel_weight = 10
        vertical_speed_weight = 12
        horizontal_weight = 0.5
    else:  # normal_descent
        angle_weight = 12
        angular_vel_weight = 8
        vertical_speed_weight = 6
        horizontal_weight = 2

    # Calculate a combined stability score (lower is better)
    stability_score = (angle_margin * angle_weight + 
                       angular_vel_margin * angular_vel_weight + 
                       vertical_speed_margin * vertical_speed_weight + 
                       horizontal_position_margin * horizontal_weight)

    # Predict if we're accelerating downward (need to act now)
    vy_change = vy - vy_pre
    is_accelerating_down = vy_change > 0.008 and vy > 0.1

    # Priority-based decision logic
    if phase == "final_approach":
        # Prioritize vertical stabilization and landing
        if abs(vy) > 0.15:
            return 2  # Fire main engine to slow down
        elif abs(angle) > 0.01:
            if angle > 0:
                return 3  # Fire right engine to rotate left
            else:
                return 1  # Fire left engine to rotate right
        elif abs(angular_vel) > 0.01:
            if angular_vel > 0:
                return 3  # Fire right engine to slow rotation
            else:
                return 1  # Fire left engine to slow rotation
        else:
            return 0  # Maintain current state

    elif phase == "critical_descent":
        # Need to decelerate quickly
        if abs(vy) > 0.3 or is_accelerating_down:
            return 2  # Fire main engine to slow down
        elif abs(angle) > 0.01:
            if angle > 0:
                return 3  # Fire right engine to rotate left
            else:
                return 1  # Fire left engine to rotate right
        elif abs(angular_vel) > 0.01:
            if angular_vel > 0:
                return 3  # Fire right engine to slow rotation
            else:
                return 1  # Fire left engine to slow rotation
        else:
            return 0  # Maintain current state

    elif stability_score > 7.0:
        # Unstable condition - prioritize stabilization
        if abs(angle) > 0.01:
            if angle > 0:
                return 3  # Fire right engine to rotate left
            else:
                return 1  # Fire left engine to rotate right
        elif abs(angular_vel) > 0.01:
            if angular_vel > 0:
                return 3  # Fire right engine to slow rotation
            else:
                return 1  # Fire left engine to slow rotation
        else:
            # If not angle/rotation related, try to reduce vertical speed
            if abs(vy) > 0.15:
                return 2  # Fire main engine to slow down
            else:
                return 0  # Maintain current state

    else:
        # Normal descent - control horizontal position and maintain stability
        if abs(x) > 0.08:
            # Correct horizontal position
            if x > 0:
                return 1  # Fire left engine to move right
            else:
                return 3  # Fire right engine to move left
        elif abs(angle) > 0.003:
            # Align orientation
            if angle > 0:
                return 3  # Fire right engine to rotate left
            else:
                return 1  # Fire left engine to rotate right
        elif abs(angular_vel) > 0.003:
            # Reduce angular velocity
            if angular_vel > 0:
                return 3  # Fire right engine to slow rotation
            else:
                return 1  # Fire left engine to slow rotation
        else:
            # Maintain current descent rate
            if abs(vy) > 0.15:
                return 2  # Fire main engine to slow down
            else:
                return 0  # Do nothing

    return 0  # Fallback

