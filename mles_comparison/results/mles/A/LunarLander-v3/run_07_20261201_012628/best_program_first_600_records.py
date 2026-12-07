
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
    x_pre, y_pre, vx_pre, vy_pre, angle_pre, angular_vel_pre, _, _ = s_pre

    # If already landed, do nothing
    if leg1_contact == 1 and leg2_contact == 1:
        return 0

    # Compute dynamic risk score with refined weights
    risk_score = 0.0
    
    # Refined dynamic weights based on altitude and descent rate
    vy_weight = 0.7 if y > 4.0 else 0.9  # More weight at higher altitudes
    angle_weight = 0.3 if y > 4.0 else 0.4  # More weight at higher altitudes
    angular_vel_weight = 0.25 if y > 4.0 else 0.35  # More weight at higher altitudes
    
    risk_score += abs(vy) * vy_weight
    risk_score += abs(angular_vel) * angular_vel_weight
    risk_score += abs(angle) * angle_weight
    risk_score += abs(vx) * 0.03  # Reduced weight for horizontal velocity

    # Normalize risk score
    risk_score = min(risk_score, 1.0)

    # Predict future vertical position and velocity
    predicted_y = y + vy * 0.3
    predicted_vy = vy

    # Time to ground estimate
    time_to_ground = y / abs(vy) if abs(vy) > 0.01 else 10.0

    # Determine adaptive phase with refined thresholds
    if y > 7.0:
        phase = "high"
    elif y > 3.0:
        phase = "mid"
    else:
        phase = "low"

    # Compute state trends
    delta_y = y - y_pre
    delta_vy = vy - vy_pre
    delta_angle = angle - angle_pre
    delta_angular_vel = angular_vel - angular_vel_pre

    # Action prioritization logic
    # 1. If risk is high, stabilize first
    if risk_score > 0.7:
        # Stabilize vertical speed first
        if abs(vy) > 0.6:
            return 2  # Fire main engine
        # Then stabilize orientation
        elif abs(angle) > 0.03:
            if angle > 0:
                return 3  # Fire right engine to rotate left
            else:
                return 1  # Fire left engine to rotate right
        elif abs(angular_vel) > 0.03:
            if angular_vel > 0:
                return 1  # Fire left engine to reduce clockwise rotation
            else:
                return 3  # Fire right engine to reduce counter-clockwise rotation
        else:
            return 0  # Stable, no action needed
    # 2. If in low phase, focus on precise landing
    elif phase == "low":
        # Check if we're close to the target position
        target_distance = abs(x) + abs(y)
        
        # If we're close to target and stable, land precisely
        if target_distance < 0.3 and abs(vy) < 0.3 and abs(angle) < 0.02:
            # Focus on minimizing vertical speed and angle
            if abs(vy) > 0.15:
                return 2  # Fire main engine
            elif abs(angle) > 0.01:
                if angle > 0:
                    return 3  # Fire right engine to rotate left
                else:
                    return 1  # Fire left engine to rotate right
            elif abs(angular_vel) > 0.01:
                if angular_vel > 0:
                    return 1  # Fire left engine to reduce clockwise rotation
                else:
                    return 3  # Fire right engine to reduce counter-clockwise rotation
            else:
                return 0  # Stable, no action needed
        else:
            # If we're far from target, prioritize position
            if abs(vx) > 0.2:
                if vx > 0:
                    return 1  # Fire left engine to slow rightward movement
                else:
                    return 3  # Fire right engine to slow leftward movement
            elif abs(vy) > 0.3:
                return 2  # Fire main engine to reduce vertical speed
            elif abs(angle) > 0.015:
                if angle > 0:
                    return 3  # Fire right engine to rotate left
                else:
                    return 1  # Fire left engine to rotate right
            elif abs(angular_vel) > 0.015:
                if angular_vel > 0:
                    return 1  # Fire left engine to reduce clockwise rotation
                else:
                    return 3  # Fire right engine to reduce counter-clockwise rotation
            else:
                return 0  # Maintain trajectory
    # 3. Mid-phase: balance deceleration and stabilization
    elif phase == "mid":
        if abs(vy) > 0.5:
            return 2  # Fire main engine
        elif abs(angle) > 0.03:
            if angle > 0:
                return 3  # Fire right engine to rotate left
            else:
                return 1  # Fire left engine to rotate right
        elif abs(angular_vel) > 0.02:
            if angular_vel > 0:
                return 1  # Fire left engine to reduce clockwise rotation
            else:
                return 3  # Fire right engine to reduce counter-clockwise rotation
        else:
            return 0  # Maintain trajectory
    # 4. High-phase: decelerate and stabilize
    else:
        if abs(vy) > 0.7:
            return 2  # Fire main engine
        elif abs(angle) > 0.03:
            if angle > 0:
                return 3  # Fire right engine to rotate left
            else:
                return 1  # Fire left engine to rotate right
        else:
            return 0  # Maintain trajectory

    # Oscillation prevention - improved logic
    if last_action in [1, 3] and abs(angle) < 0.01 and abs(angular_vel) < 0.005:
        return 0  # Avoid oscillation

    return 0  # Fallback

