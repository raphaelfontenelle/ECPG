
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

    # Hysteresis thresholds for position control
    x_threshold = max(0.05, 0.15 - y * 0.5)  # Decrease threshold as we approach ground
    y_threshold = max(0.02, 0.1 - y * 0.5)   # Decrease threshold as we approach ground

    # Phase 1: Stabilization - Handle angular velocity and angle
    if abs(angular_vel) > 0.05:
        if angular_vel > 0:
            return 3  # Fire right engine
        else:
            return 1  # Fire left engine

    # Phase 2: Angle correction
    if abs(angle) > 0.05:
        if angle > 0:
            return 3  # Fire right engine
        else:
            return 1  # Fire left engine

    # Phase 3: Vertical speed control with safety check
    if y < 1.0 and abs(vy) > 0.8:
        return 2  # Fire main engine

    # Phase 4: Final approach and landing preparation
    if y < 0.2 and abs(vy) < 0.15 and abs(angle) < 0.03:
        # If already close to target horizontally and at low vertical speed
        if abs(x) < 0.02:
            return 2  # Fire main engine for soft landing
        # Adjust horizontal position with hysteresis
        elif abs(x) > x_threshold:
            if x > 0:
                return 1  # Fire left engine
            else:
                return 3  # Fire right engine
        else:
            return 0  # Do nothing if already close

    # Phase 5: General descent control with dynamic thresholds
    if y < 0.6 and abs(vy) > 0.15:
        return 2  # Fire main engine

    # Phase 6: Horizontal positioning with hysteresis
    if abs(x) > x_threshold:
        if x > 0:
            return 1  # Fire left engine
        else:
            return 3  # Fire right engine

    # Phase 7: Final slow descent
    if y < 0.1 and abs(vy) < 0.05 and abs(angle) < 0.005:
        return 2  # Fire main engine to slow descent

    # Phase 8: Safety check for high vertical speed with angle
    if abs(vy) > 0.3 and abs(angle) > 0.1:
        # Prioritize angle correction over vertical speed if angle is large
        if angle > 0:
            return 1  # Fire left engine to reduce angle
        else:
            return 3  # Fire right engine to reduce angle

    # Default action
    return 0

