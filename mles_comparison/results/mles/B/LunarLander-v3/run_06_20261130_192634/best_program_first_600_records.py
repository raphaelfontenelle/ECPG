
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
    x, y, vx, vy, angle, ang_vel, leg1_touch, leg2_touch = s
    x_pre, y_pre, vx_pre, vy_pre, angle_pre, ang_vel_pre, leg1_pre, leg2_pre = s_pre

    # Tightened safe landing thresholds
    SAFE_ANGLE = 0.05
    SAFE_ANG_VEL = 0.05
    SAFE_VY = 0.08
    SAFE_Y = 0.01
    SAFE_VX = 0.2
    SAFE_LEG_CONTACT = 1.0

    # Compute state changes
    dx = x - x_pre
    dy = y - y_pre
    dvx = vx - vx_pre
    dvy = vy - vy_pre
    dang = angle - angle_pre
    dang_vel = ang_vel - ang_vel_pre

    # Adaptive phase thresholds (lowered for earlier intervention)
    descent_rate = abs(vy)
    angular_momentum = abs(angle) * abs(ang_vel)
    PHASE_1_Y = 20.0 - 0.1 * descent_rate - 0.5 * angular_momentum
    PHASE_2_Y = 7.0 - 0.05 * descent_rate - 0.3 * angular_momentum
    PHASE_3_Y = 1.5 - 0.02 * descent_rate  # lowered from 2.0
    PHASE_4_Y = 0.1  # lowered from 0.15

    # Lowered emergency thresholds for earlier intervention
    if abs(ang_vel) > 0.3:
        if ang_vel > 0:
            return 3
        else:
            return 1
    elif abs(vy) > 2.0:
        return 2
    elif abs(vx) > 2.0:
        if vx > 0:
            return 1
        else:
            return 3

    # Check for safe landing (both legs down, low speed, upright)
    if abs(angle) < SAFE_ANGLE and abs(ang_vel) < SAFE_ANG_VEL and abs(vy) < SAFE_VY and \
       y < SAFE_Y and leg1_touch == 1 and leg2_touch == 1:
        return 0

    # Terrain awareness: assume slope is 0.1 radians if y < 5, otherwise 0
    if y < 5.0:
        target_angle = 0.1 * (x > 0) - 0.1 * (x < 0)
    else:
        target_angle = 0.0

    # Phase 1: High-altitude — stabilize orientation and approach target
    if y > PHASE_1_Y:
        if abs(x) > 3.0:
            if x > 0:
                return 1
            else:
                return 3
        elif abs(angle - target_angle) > 0.3:
            if angle > target_angle:
                return 3
            else:
                return 1
        else:
            return 0

    # Phase 2: Mid-descent — control descent rate and approach path
    elif y > PHASE_2_Y:
        if vy < -2.0 or vy > 1.5:
            return 2
        elif abs(x) > 1.5:
            if x > 0:
                return 1
            else:
                return 3
        elif abs(angle - target_angle) > 0.15:
            if angle > target_angle:
                return 3
            else:
                return 1
        else:
            return 0

    # Phase 3: Final descent — aggressive vertical deceleration (lower threshold)
    elif y > PHASE_3_Y:
        if vy < -1.5 or vy > 0.8:
            return 2
        elif abs(angle - target_angle) > 0.1:
            if angle > target_angle:
                return 3
            else:
                return 1
        else:
            return 0

    # Phase 4: Touchdown — minimal vertical velocity, legs contact (prioritize vertical)
    else:
        # Very close — prioritize vertical velocity reduction, even if angle is slightly off
        if y < PHASE_4_Y:
            if abs(vy) > 0.1:
                return 2
            elif leg1_touch == 0 or leg2_touch == 0:
                if abs(vy) > 0.05:
                    return 2
                else:
                    return 0
            else:
                return 0
        else:
            # Near ground — prioritize vertical velocity before orientation (vertical priority)
            if abs(vy) > 0.4:
                return 2
            elif abs(angle - target_angle) > 0.12:
                if angle > target_angle:
                    return 3
                else:
                    return 1
            else:
                # Gentle hover correction: adjust horizontal without rotating (only if necessary)
                if abs(vx) > 0.5:
                    if vx > 0:
                        return 1
                    else:
                        return 3
                else:
                    return 0

    # Fallback: predictive correction using derivatives
    if abs(dvy) > 0.3:
        return 2
    elif abs(dang) > 0.08:
        if angle > target_angle:
            return 3
        else:
            return 1
    elif abs(vx) > 0.7:
        if vx > 0:
            return 1
        else:
            return 3
    else:
        return 0

