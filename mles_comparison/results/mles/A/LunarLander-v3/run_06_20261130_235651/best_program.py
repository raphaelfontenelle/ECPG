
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

    # Check if already landed
    if leg1_contact == 1 and leg2_contact == 1:
        return 0

    # Compute gradients
    dx = x - s_pre[0]
    dy = y - s_pre[1]
    dvx = vx - s_pre[2]
    dvy = vy - s_pre[3]
    d_angle = angle - s_pre[4]
    d_angular_vel = angular_vel - s_pre[5]

    # Predict next state using simple integration with acceleration effects
    predicted_x = x + dx
    predicted_y = y + dy
    predicted_vx = vx + dvx
    predicted_vy = vy + dvy
    predicted_angle = angle + d_angle
    predicted_angular_vel = angular_vel + d_angular_vel

    # Dynamic thresholds with adaptive sensitivity
    safe_vertical_speed = max(0.02, 0.20 - (y * 0.015))
    safe_tilt = max(0.005, 0.05 - (y * 0.004))
    safe_angular_velocity = max(0.003, 0.02 - (y * 0.002))

    # Compute landing readiness metric (how aligned with target and safe)
    distance_to_target = (x ** 2 + y ** 2) ** 0.5
    landing_readiness = 1.0 - min(1.0, distance_to_target / 2.0)

    # Adjust weights dynamically based on landing readiness
    weight_vy = 1.0 + (1.0 - landing_readiness) * 0.5
    weight_angle = 3.0 + (1.0 - landing_readiness) * 2.0
    weight_angular_vel = 1.5 + (1.0 - landing_readiness) * 1.0

    # Compute risk score
    risk_score = 0.0

    risk_vy = abs(predicted_vy) - safe_vertical_speed
    risk_angle = abs(predicted_angle) - safe_tilt
    risk_angular_vel = abs(predicted_angular_vel) - safe_angular_velocity

    if risk_vy > 0:
        risk_score += risk_vy * weight_vy
    if risk_angle > 0:
        risk_score += risk_angle * weight_angle
    if risk_angular_vel > 0:
        risk_score += risk_angular_vel * weight_angular_vel

    # Hysteresis factor dynamically adjusted
    hysteresis_factor = 0.75 + (1.0 - landing_readiness) * 0.25

    # Action selection logic
    if y > 2.0:
        # High altitude: stabilize and control descent
        if abs(predicted_vy) > safe_vertical_speed * hysteresis_factor:
            return 2
        elif abs(predicted_angle) > safe_tilt * hysteresis_factor:
            return 3 if predicted_angle > 0 else 1
        else:
            return 0
    elif y > 0.5:
        # Mid-altitude: prioritize risk management
        if risk_score > 0.7:
            if abs(predicted_angle) > safe_tilt * hysteresis_factor:
                return 3 if predicted_angle > 0 else 1
            elif abs(predicted_vy) > safe_vertical_speed * hysteresis_factor:
                return 2
            else:
                return 0
        else:
            return 0
    else:
        # Near ground: focus on soft landing
        if abs(predicted_vy) > safe_vertical_speed * hysteresis_factor:
            return 2
        elif abs(predicted_angle) > safe_tilt * hysteresis_factor:
            return 3 if predicted_angle > 0 else 1
        elif abs(predicted_angular_vel) > safe_angular_velocity * hysteresis_factor:
            return 3 if predicted_angular_vel > 0 else 1
        else:
            return 0

    # Fallback
    return last_action

