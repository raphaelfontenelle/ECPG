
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

    # Define adaptive thresholds and gains
    PHASE_1_HEIGHT = 2.0
    PHASE_2_HEIGHT = 0.5
    PHASE_3_HEIGHT = 0.15  # Start soft landing earlier
    FINAL_APPROACH_X = 0.15

    SAFE_VY = 0.1
    SAFE_VX = 0.1
    SAFE_ANGLE = 0.1
    SAFE_ANG_VEL = 0.05

    HOVER_HEIGHT = 0.05
    HOVER_DURATION = 5  # Longer hover buffer

    # Compute accelerations
    ax = vx - vx_pre
    ay = vy - vy_pre
    aa = angle - angle_pre
    aang = ang_vel - ang_vel_pre

    # Check for safe landing (tighter conditions)
    if (leg1 == 1 and leg2 == 1 and abs(y) < 0.02 and abs(vy) < SAFE_VY * 0.3 and 
        abs(angle) < SAFE_ANGLE * 0.3 and abs(ang_vel) < SAFE_ANG_VEL * 0.3 and abs(x) < 0.03):
        return 0

    # Detect ineffective engine firing
    if last_action == 2:
        if ay < 0 or vy > 0.3:  # Not helping or rising too fast
            if vy < -0.3:
                return 2
            else:
                return 0

    # Dynamic gains based on altitude and proximity
    if y > PHASE_1_HEIGHT:
        # High-altitude: aggressive control, prioritize descent and orientation
        g_vx = 0.8
        g_vy = 0.8
        g_angle = 0.8
        g_ang_vel = 0.8
        g_x = 0.0
    elif y > PHASE_2_HEIGHT:
        # Medium-altitude: reduce vertical gain, focus on orientation
        g_vx = 0.6
        g_vy = 0.5
        g_angle = 0.7
        g_ang_vel = 0.7
        g_x = 0.3
    else:
        # Low-altitude: soft landing phase
        g_vx = 0.3
        g_vy = 0.2
        g_angle = 0.5
        g_ang_vel = 0.5
        g_x = 0.5

    # Compute errors
    x_err = x
    vx_err = vx
    y_err = y
    vy_err = vy
    angle_err = angle
    ang_vel_err = ang_vel

    # Proportional correction with dynamic scaling
    if y > PHASE_3_HEIGHT:
        # Phase 1 & 2: use velocity-based control with momentum correction
        if abs(angle_err) > SAFE_ANGLE * 1.5:
            if angle_err > 0:
                return 3
            else:
                return 1
        elif abs(ang_vel_err) > SAFE_ANG_VEL * 1.5:
            if ang_vel_err > 0:
                return 3
            else:
                return 1
        else:
            # Vertical: correct if moving too fast
            if vy_err < -0.5:
                return 2
            elif vy_err > 0.3:
                return 2
            # Horizontal: use scaled correction based on velocity and position
            elif abs(x_err) > FINAL_APPROACH_X:
                if vx_err > 0.3:
                    return 1
                elif vx_err < -0.3:
                    return 3
                else:
                    return 0
            else:
                # Final approach: proportional correction
                if abs(x_err) > 0.05:
                    if x_err > 0:
                        if vx_err > 0.1 * g_x:
                            return 1
                        elif vx_err < -0.1 * g_x:
                            return 3
                        else:
                            return 0
                    else:
                        if vx_err < -0.1 * g_x:
                            return 3
                        elif vx_err > 0.1 * g_x:
                            return 1
                        else:
                            return 0
                else:
                    # Very close, minimal action
                    if abs(vx_err) < 0.02 and abs(angle_err) < 0.03 and abs(ang_vel_err) < 0.03:
                        return 0
                    elif abs(x_err) > 0.02:
                        if vx_err > 0.05:
                            return 1
                        elif vx_err < -0.05:
                            return 3
                        else:
                            return 0
                    else:
                        return 0
    else:
        # Phase 3: soft landing — prioritize stability
        # Hover if conditionally stable
        if y < HOVER_HEIGHT and abs(vy) < 0.05 and abs(angle) < SAFE_ANGLE * 0.6 and abs(ang_vel) < SAFE_ANG_VEL * 0.6:
            # Dead zone: if very stable, wait
            if abs(vy) < 0.02 and abs(x) < 0.03:
                return 0
            else:
                # Minimal correction
                if abs(x) > 0.05:
                    if x > 0:
                        return 1
                    else:
                        return 3
                else:
                    return 0
        else:
            # Vertical control: very soft
            if vy > 0.1 or vy < -0.2:
                return 2
            else:
                # Orientation control
                if abs(angle) > SAFE_ANGLE * 0.8:
                    if angle > 0:
                        return 3
                    else:
                        return 1
                elif abs(ang_vel) > SAFE_ANG_VEL * 0.8:
                    if ang_vel > 0:
                        return 3
                    else:
                        return 1
                else:
                    # Horizontal correction with momentum-aware logic
                    if abs(x) > 0.08:
                        if vx > 0.05:
                            return 1
                        elif vx < -0.05:
                            return 3
                        else:
                            return 0
                    else:
                        # Final touch: if drifting, apply tiny correction
                        if abs(vx) > 0.02 and abs(x) > 0.02:
                            if vx > 0.02:
                                return 1
                            elif vx < -0.02:
                                return 3
                            else:
                                return 0
                        else:
                            return 0

    return 0

