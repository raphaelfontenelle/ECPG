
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

    # Define phase thresholds and safety thresholds
    DESCENT_PHASE = y > 0.3
    LANDING_APPROACH = y >= 0.05 and y <= 0.3
    HOVER_PHASE = y < 0.05  # Reduced from 0.1 for earlier hover control

    SAFE_ANGLE = 0.05
    SAFE_ANGULAR_VELOCITY = 0.05
    SAFE_VX = 0.1
    SAFE_VY = 0.06  # Relaxed from 0.04 to allow smoother final descent
    SAFE_GROUND = leg1 == 1 and leg2 == 1

    # Check for safe landing
    if SAFE_GROUND and abs(angle) < SAFE_ANGLE and abs(ang_vel) < SAFE_ANGULAR_VELOCITY and abs(vy) < SAFE_VY and abs(vx) < SAFE_VX:
        return 0  # Do nothing: landing successful

    # Step 1: Emergency crash avoidance (triggered earlier, with angular velocity check)
    if vy > 0.3 or abs(ang_vel) > 0.2:  # Increased vy threshold for robustness
        return 2  # Fire main engine to brake

    # Step 2: Orientation Stabilization (priority)
    if abs(ang_vel) > SAFE_ANGULAR_VELOCITY * 2:
        if angle < 0:
            return 1
        else:
            return 3
    elif abs(angle) > SAFE_ANGLE * 1.5:
        if angle < 0:
            return 1
        else:
            return 3
    else:
        pass

    # Step 3: Vertical Control - Phase-based
    if DESCENT_PHASE:
        ky_p, ky_d = 0.7, 0.5
        vertical_control = -ky_p * y - ky_d * vy
        if vertical_control > 0.08:
            return 2
        elif vertical_control < -0.08:
            return 0
        else:
            return 0
    elif LANDING_APPROACH:
        ky_p, ky_d = 1.1, 0.7
        vertical_control = -ky_p * y - ky_d * vy
        if vertical_control > 0.06:
            return 2
        elif vertical_control < -0.06:
            return 0
        else:
            if vy > 0.1:
                return 2
            else:
                return 0
    else:  # HOVER_PHASE
        # Use PD control for stability with reduced gains
        ky_p, ky_d = 0.3, 0.25  # Reduced further for smoother hover
        vertical_control = -ky_p * y - ky_d * vy

        # Apply larger deadband to avoid chattering (increased from 0.015 to 0.02)
        if abs(vertical_control) < 0.02:
            return 0
        elif vertical_control > 0.02:
            return 2
        else:
            return 0

    # Step 4: Horizontal Control - Phase-based
    if DESCENT_PHASE:
        kx_p, kx_d = 0.6, 0.25
        horizontal_control = -kx_p * x - kx_d * vx
        if abs(horizontal_control) > 0.02:
            if horizontal_control < 0:
                return 1
            else:
                return 3
        else:
            return 0
    elif LANDING_APPROACH:
        kx_p, kx_d = 0.6, 0.35  # Reduced from 0.8 to prevent overcorrection
        horizontal_control = -kx_p * x - kx_d * vx
        if abs(horizontal_control) > 0.01:
            if horizontal_control < 0:
                return 1
            else:
                return 3
        else:
            return 0
    else:  # HOVER_PHASE
        kx_p, kx_d = 0.3, 0.2  # Reduced from 0.5 for smoothness
        horizontal_control = -kx_p * x - kx_d * vx

        # Apply larger deadband (increased from 0.008 to 0.01)
        if abs(horizontal_control) > 0.01:
            if horizontal_control < 0:
                return 1
            else:
                return 3
        else:
            # Increase bias correction threshold to 0.07 for earlier drift correction
            if abs(x) > 0.07 and abs(vx) < 0.01:
                if x > 0:
                    return 1
                else:
                    return 3
            else:
                # Add angular bias correction to prevent drift in hover
                if abs(angle) > 0.05 and abs(ang_vel) < 0.01:
                    if angle < 0:
                        return 1
                    else:
                        return 3
                else:
                    return 0

    return 0

