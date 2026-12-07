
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
    x, y, vx, vy, angle, ang_vel, leg1, leg2 = s
    x_pre, y_pre, vx_pre, vy_pre, angle_pre, ang_vel_pre, leg1_pre, leg2_pre = s_pre

    dvx = vx - vx_pre
    dvy = vy - vy_pre
    dang_vel = ang_vel - ang_vel_pre

    # Refined dynamic thresholds
    SAFE_Y_LOW = 0.15      # Increased from 0.05 to allow more time for vertical damping
    SAFE_Y_HIGH = 1.0      # Maintained for earlier position control
    SAFE_X = 0.18          # Increased from 0.10 to allow smoother horizontal correction
    SAFE_ANGLE = 0.15
    SAFE_ANGVEL = 0.05
    SAFE_VY_LANDING = 0.1
    SAFE_VX_LANDING = 0.05
    SAFE_VX_CORR = 0.15    # Reduced from 0.2 to enable earlier lateral correction

    # Refined dynamic weights
    if y > SAFE_Y_HIGH:
        w_pos = 0.4
        w_vel = 0.2
        w_angle = 0.4
    elif y > SAFE_Y_LOW:
        w_pos = 0.5
        w_vel = 0.5  # Increased emphasis on vertical velocity during mid-descent
        w_angle = 0.2
    else:
        w_pos = 0.3
        w_vel = 0.6  # Increased emphasis on velocity control near landing
        w_angle = 0.2

    # Safe landing check (tighter)
    if leg1 == 1 and leg2 == 1 and abs(vy) < SAFE_VY_LANDING and abs(angle) < SAFE_ANGLE * 0.2 and abs(ang_vel) < SAFE_ANGVEL:
        return 0

    # Step 1: Correct orientation (highest priority)
    if abs(angle) > SAFE_ANGLE:
        if angle > 0:
            return 3
        else:
            return 1
    elif abs(ang_vel) > SAFE_ANGVEL * 1.5:
        if ang_vel > 0:
            return 3
        else:
            return 1

    # Step 2: Control vertical velocity
    if y > SAFE_Y_LOW:
        vy_threshold = 0.5 * (y + 0.5)  # Increased multiplier for earlier braking
        if abs(vy) > vy_threshold or dvy > 0.2:  # Increased dvy threshold for responsiveness
            return 2
    else:
        if abs(vy) > SAFE_VY_LANDING:
            return 2

    # Step 3: Control horizontal position and velocity
    if abs(x) > SAFE_X:
        if x > 0:
            return 1
        else:
            return 3
    elif abs(vx) > SAFE_VX_LANDING:
        if vx > 0:
            return 1
        else:
            return 3
    elif abs(vx) > SAFE_VX_CORR:  # Proactive correction for significant lateral drift
        if vx > 0:
            return 1
        else:
            return 3

    # If all errors are within tolerance, do nothing
    return 0

