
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

    # Physics-based prediction with momentum-aware approach
    dt = 0.1
    predicted_x = x + vx * dt
    predicted_y = y + vy * dt
    predicted_angle = angle + angular_vel * dt
    predicted_vy = vy - 0.012 * dt  # Slightly reduced gravity effect
    
    # Compute desired angle to align with landing slope using momentum
    dx_pre = x - s_pre[0]
    dy_pre = y - s_pre[1]
    slope = dx_pre / dy_pre if abs(dy_pre) > 1e-5 else 0.0
    desired_angle = -slope * 0.9  # Increased alignment sensitivity
    
    # Angle error
    angle_error = predicted_angle - desired_angle

    # Dynamic weights with momentum-aware normalization
    weight_vy = 12.0 + 2.5 * abs(vy)
    weight_angle = 8.0 + 1.5 * abs(angle)
    weight_angular_vel = 6.0 + 1.5 * abs(angular_vel)
    weight_x = 0.4 + 0.04 * abs(x)
    weight_y = 0.4 + 0.04 * abs(y)

    # Normalize using adaptive maximum values
    max_vy = max(1.2, 1.0 + abs(vy) * 0.4)
    max_angle = max(0.4, 0.2 + abs(angle) * 0.15)
    max_angular_vel = max(0.4, 0.15 + abs(angular_vel) * 0.25)
    max_x = max(1.2, 1.0 + abs(x) * 0.25)
    max_y = max(1.2, 1.0 + abs(y) * 0.25)

    # Enhanced cost function with momentum consideration
    momentum_factor = 1.0 + 0.05 * (abs(vx) + abs(vy) + abs(angular_vel))  # Reduced momentum sensitivity
    
    normalized_cost = (
        abs(predicted_vy) * weight_vy / max_vy +
        abs(angle_error) * weight_angle / max_angle +
        abs(angular_vel) * weight_angular_vel / max_angular_vel +
        abs(x) * weight_x / max_x +
        abs(y) * weight_y / max_y
    ) / momentum_factor

    # Adaptive safety thresholds based on proximity and velocity
    safe_vy = max(0.04, 0.12 - y * 0.03)  # Slightly more conservative
    safe_angle = max(0.008, 0.025 - y * 0.012)  # Slightly more conservative
    safe_angular_vel = max(0.008, 0.025 - y * 0.012)  # Slightly more conservative

    # Recovery mode if unstable or too far from safe zone
    if abs(vy) > 1.2 or abs(angle) > 0.6 or abs(angular_vel) > 0.4 or abs(x) > 1.2:
        # Prioritize stabilization with momentum consideration
        if abs(angular_vel) > 0.12:
            return 3 if angular_vel > 0 else 1
        elif abs(angle_error) > 0.12:
            return 3 if angle_error > 0 else 1
        elif abs(vy) > 0.6:
            return 2
        else:
            return 0

    # Phase-based decision logic with smooth transitions
    if normalized_cost > 20 or abs(vy) > 0.9 or abs(angle) > 0.3 or abs(angular_vel) > 0.25:
        # Stabilization phase
        if abs(angular_vel) > 0.1:
            return 3 if angular_vel > 0 else 1
        elif abs(angle_error) > 0.1:
            return 3 if angle_error > 0 else 1
        elif abs(vy) > 0.5:
            return 2
        else:
            return 0
    elif abs(vy) > safe_vy and predicted_y < 0.6:
        # Descent control
        return 2
    elif abs(angle_error) > safe_angle:
        # Orientation control
        return 3 if angle_error > 0 else 1
    elif abs(angular_vel) > safe_angular_vel:
        # Angular velocity control
        return 3 if angular_vel > 0 else 1
    elif abs(vy) < safe_vy and abs(y) < 0.05 and abs(angle) < 0.005:
        # Final approach
        return 2
    elif abs(x) > 0.05 and y > 0.1:
        # Horizontal alignment
        return 3 if x > 0 else 1
    else:
        # Default action
        return 0

