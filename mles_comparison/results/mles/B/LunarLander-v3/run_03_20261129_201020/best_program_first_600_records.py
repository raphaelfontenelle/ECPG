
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
    if s[6] == 1 and s[7] == 1 and abs(s[3]) < 0.05 and abs(s[4]) < 0.03 and abs(s[5]) < 0.003:
        return 0

    # Compute state deltas
    dx = s[0] - s_pre[0]
    dy = s[1] - s_pre[1]
    dvx = s[2] - s_pre[2]
    dvy = s[3] - s_pre[3]
    dangle = s[4] - s_pre[4]
    domega = s[5] - s_pre[5]

    # Project 1 step ahead
    proj_x = s[0] + dx + dvx
    proj_y = s[1] + dy + dvy
    proj_vx = s[2] + dvx
    proj_vy = s[3] + dvy
    proj_angle = s[4] + dangle
    proj_omega = s[5] + domega

    # Define altitude-based phase control with tighter thresholds
    if s[1] > 0.4:  # Phase 1: High Altitude
        SAFE_ANGLE = 0.10
        SAFE_ANGULAR_VEL = 0.03
        SAFE_VERT_SPEED = 0.5
        SAFE_HORIZ_SPEED = 0.10
        SAFE_HEIGHT = 0.4
        URGENCY_SCALE = 1.0
    elif s[1] > 0.15:  # Phase 2: Medium Altitude
        SAFE_ANGLE = 0.08
        SAFE_ANGULAR_VEL = 0.02
        SAFE_VERT_SPEED = 0.25
        SAFE_HORIZ_SPEED = 0.07
        SAFE_HEIGHT = 0.15
        URGENCY_SCALE = 1.5
    else:  # Phase 3: Low Altitude - precision landing
        SAFE_ANGLE = 0.03
        SAFE_ANGULAR_VEL = 0.003
        SAFE_VERT_SPEED = 0.10
        SAFE_HORIZ_SPEED = 0.03
        SAFE_HEIGHT = 0.1
        URGENCY_SCALE = 5.0  # Increased urgency for more aggressive final control

    TARGET_X = 0.0

    # Compute urgencies (adaptive scaling)
    angle_urgency = max(0, abs(proj_angle) - SAFE_ANGLE) * 2.0 * URGENCY_SCALE
    ang_vel_urgency = max(0, abs(proj_omega) - SAFE_ANGULAR_VEL) * 2.0 * URGENCY_SCALE
    vert_urgency = max(0, abs(proj_vy) - SAFE_VERT_SPEED) * 2.5 * URGENCY_SCALE
    horiz_urgency = max(0, abs(proj_vx) - SAFE_HORIZ_SPEED) * 1.5 * URGENCY_SCALE
    height_urgency = 0.0
    if s[1] < SAFE_HEIGHT:
        height_urgency = (SAFE_HEIGHT - s[1]) * 4.0

    # Position risk
    pos_risk = abs(s[0] - TARGET_X)
    if s[0] > TARGET_X:
        pos_dir = -1
    elif s[0] < TARGET_X:
        pos_dir = 1
    else:
        pos_dir = 0

    # Immediate landing protocol for very low height (phase 3 only)
    if s[1] < 0.1:  # Earlier transition to precision landing
        # If descending too fast, fire main engine
        if s[3] < -0.15:
            return 2
        # If ascending, correct angle if needed
        elif s[3] > 0.0:
            if abs(s[4]) > 0.03:  # Stricter angle threshold
                if s[4] > 0:
                    return 3
                else:
                    return 1
            else:
                return 0
        # If nearly upright and descending slowly, land
        elif abs(s[3]) < 0.05 and abs(s[4]) < 0.03:
            return 0
        # Otherwise, correct angle first
        elif abs(s[4]) > 0.03:
            if s[4] > 0:
                return 3
            else:
                return 1
        # If angle ok but horizontal velocity too high, use side engines
        elif abs(s[2]) > 0.08:
            if s[2] > 0:  # moving right, want to go left
                return 1
            else:
                return 3
        else:
            return 0

    # Fast descent: prioritize vertical control
    if s[3] < -0.4:
        return 2

    # Fast ascent: reduce thrust
    if s[3] > 0.3:
        return 0

    # Rank urgencies
    urgencies = {
        'angle': angle_urgency,
        'angular_vel': ang_vel_urgency,
        'vertical': vert_urgency,
        'horizontal': horiz_urgency,
        'height': height_urgency,
        'position': pos_risk
    }

    max_urgency = max(urgencies.values())

    if max_urgency == urgencies['angle']:
        if proj_angle > 0:
            return 3
        else:
            return 1
    elif max_urgency == urgencies['angular_vel']:
        if proj_omega > 0:
            return 3
        else:
            return 1
    elif max_urgency == urgencies['vertical']:
        if proj_vy < -0.2:
            return 2
        elif proj_vy > 0.2:
            return 2
        else:
            return 0
    elif max_urgency == urgencies['horizontal']:
        # Reduced hysteresis for faster response
        if last_action == 1 and proj_vx > -0.02:
            return 0
        elif last_action == 3 and proj_vx < 0.02:
            return 0
        else:
            if proj_vx > 0.05:
                return 1
            elif proj_vx < -0.05:
                return 3
            else:
                # Small correction towards target
                if s[0] > TARGET_X:
                    return 1
                elif s[0] < TARGET_X:
                    return 3
                else:
                    return 0
    elif max_urgency == urgencies['height']:
        if abs(s[3]) > 0.2:
            return 2
        else:
            return 0
    else:  # position
        if abs(s[0] - TARGET_X) > 0.05:  # Tighter position threshold
            if s[0] > TARGET_X:
                return 1
            else:
                return 3
        else:
            return 0

