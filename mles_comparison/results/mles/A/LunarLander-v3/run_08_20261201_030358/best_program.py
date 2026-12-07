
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

    # Compute distance to target
    dist_to_target = (x**2 + y**2)**0.5

    # Dynamic threshold adaptation based on proximity to target
    if dist_to_target > 2.5:
        safe_vertical_speed = 0.4
        safe_angle = 0.25
        safe_angular_velocity = 0.25
        threshold_scale = 1.0
    elif dist_to_target > 1.0:
        safe_vertical_speed = 0.25
        safe_angle = 0.15
        safe_angular_velocity = 0.15
        threshold_scale = 1.2
    else:
        safe_vertical_speed = 0.1
        safe_angle = 0.05
        safe_angular_velocity = 0.05
        threshold_scale = 1.5

    # Scale thresholds
    safe_vertical_speed *= threshold_scale
    safe_angle *= threshold_scale
    safe_angular_velocity *= threshold_scale

    # Compute deviations from safe state
    y_deviation = abs(vy) - safe_vertical_speed
    angle_deviation = abs(angle) - safe_angle
    angular_vel_deviation = abs(angular_vel) - safe_angular_velocity
    x_deviation = abs(vx)

    # Adaptive hysteresis based on recent changes
    angle_change = abs(angle - s_pre[4])
    angular_vel_change = abs(angular_vel - s_pre[5])
    hysteresis_angle = max(0.005, angle_change * 0.5)
    hysteresis_angular_vel = max(0.005, angular_vel_change * 0.5)
    hysteresis_vertical = max(0.005, abs(vy - s_pre[3]) * 0.5)

    # Prioritization weights with interaction awareness
    weight_angular_vel = 3.0
    weight_vertical = 3.0
    weight_angle = 2.5
    weight_horizontal = 0.8

    # Compute priority scores
    priority_angular_vel = angular_vel_deviation * weight_angular_vel
    priority_vertical = y_deviation * weight_vertical
    priority_angle = angle_deviation * weight_angle
    priority_horizontal = x_deviation * weight_horizontal

    # Prioritize based on highest priority score
    max_priority = max(priority_angular_vel, priority_vertical, priority_angle, priority_horizontal)

    # Define action selection logic with predictive control
    if max_priority == priority_angular_vel and angular_vel_deviation > hysteresis_angular_vel:
        # Stabilize angular velocity
        if angular_vel > 0:
            return 3  # Fire right engine
        else:
            return 1  # Fire left engine

    elif max_priority == priority_vertical and y_deviation > hysteresis_vertical:
        # Reduce vertical speed
        return 2  # Fire main engine

    elif max_priority == priority_angle and angle_deviation > hysteresis_angle:
        # Correct angle
        if angle > 0:
            return 3  # Fire right engine
        else:
            return 1  # Fire left engine

    elif max_priority == priority_horizontal:
        # Correct horizontal speed
        if vx > 0:
            return 1  # Fire left engine
        else:
            return 3  # Fire right engine

    # Near target and relatively stable - prioritize gentle braking and stabilization
    elif dist_to_target < 0.5 and abs(vy) < safe_vertical_speed * 0.7 and abs(angle) < safe_angle * 0.7:
        # If still descending, fire main engine to slow down gently
        if vy > 0.02:
            return 2  # Fire main engine to gently brake
        # If angle is not aligned, correct it
        elif abs(angle) > 0.01:
            if angle > 0:
                return 3  # Fire right engine
            else:
                return 1  # Fire left engine
        # If angular velocity is not zero, reduce it
        elif abs(angular_vel) > 0.01:
            if angular_vel > 0:
                return 3  # Fire right engine
            else:
                return 1  # Fire left engine
        else:
            return 0  # Do nothing

    # Use last action with smoothing to avoid oscillation, but consider dynamics
    elif last_action != 0:
        # Apply smoothing: if last action was relevant, continue it
        if abs(angle) > 0.01 or abs(angular_vel) > 0.01:
            return last_action
        elif abs(vy) > safe_vertical_speed * 0.4:
            return 2  # Fire main engine to reduce vertical speed
        else:
            return 0  # Do nothing

    # Final fallback
    return 0

