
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

    # Define safe landing criteria (more adaptive and conservative)
    SAFE_ANGLE = 0.1
    SAFE_ANG_VEL = 0.1
    SAFE_VY = 0.5  # increased to allow slightly higher safe touch-down speed
    SAFE_Y = 0.05  # stricter
    SAFE_VX = 0.3
    SAFE_LEG_CONTACT = 1.0

    # Compute state changes
    dx = x - x_pre
    dy = y - y_pre
    dvx = vx - vx_pre
    dvy = vy - vy_pre
    dang = angle - angle_pre
    dang_vel = ang_vel - ang_vel_pre

    # Compute momentum-based energy budget (reweighted)
    kinetic_energy = 0.5 * (vx**2 + vy**2)
    potential_energy = y
    orientation_energy = angle**2 + ang_vel**2

    energy_budget = 0.5 * kinetic_energy + 0.2 * potential_energy + 0.3 * orientation_energy  # increased orientation weight

    # Define phase boundaries (more conservative)
    PHASE_1_ENERGY = 150.0
    PHASE_2_ENERGY = 50.0
    PHASE_3_ENERGY = 5.0  # reduced to start soft landing earlier
    PHASE_4_Y = 0.1  # lower to enforce control closer to ground

    # Landing confidence score (prioritized stability)
    landing_confidence = 0.0
    if y < 0.5:
        landing_confidence += 0.3 * (1.0 - y / 0.5)  # reduced weight on proximity
    if abs(angle) < 0.2:
        landing_confidence += 0.35  # increased weight on orientation
    if abs(vy) < 0.5:
        landing_confidence += 0.2 * (1.0 - abs(vy) / 0.5)
    if leg1_touch == 1 and leg2_touch == 1:
        landing_confidence += 0.1

    # Safe landing check
    if abs(angle) < SAFE_ANGLE and abs(ang_vel) < SAFE_ANG_VEL and abs(vy) < SAFE_VY and \
       y < SAFE_Y and leg1_touch == 1 and leg2_touch == 1:
        return 0

    # Emergency overrides (triggered earlier)
    if abs(ang_vel) > 0.8:  # tighter threshold
        if ang_vel > 0:
            return 3
        else:
            return 1
    elif abs(vy) > 3.5:
        return 2
    elif abs(vx) > 1.5:  # tighter horizontal drift control
        if vx > 0:
            return 1
        else:
            return 3

    # Compute target orientation
    target_angle = 0.1 * (x > 0) - 0.1 * (x < 0)

    # Phase 1: High-energy — stabilize orientation first
    if energy_budget > PHASE_1_ENERGY:
        if abs(angle - target_angle) > 0.4:
            if angle > target_angle:
                return 3
            else:
                return 1
        elif vy > 1.0:
            return 2
        elif abs(x) > 3.0:
            if x > 0:
                return 1
            else:
                return 3
        else:
            return 0

    # Phase 2: Mid-energy — balance orientation and descent
    elif energy_budget > PHASE_2_ENERGY:
        if vy > 1.5 or vy < -2.0:
            return 2
        elif abs(angle - target_angle) > 0.2:
            if angle > target_angle:
                return 3
            else:
                return 1
        elif abs(x) > 2.0:
            if x > 0:
                return 1
            else:
                return 3
        else:
            return 0

    # Phase 3: Low-energy — soft landing focus
    elif energy_budget > PHASE_3_ENERGY:
        if y < 1.0:
            if abs(vy) > 0.6:
                return 2
            elif abs(angle - target_angle) > 0.15:
                if angle > target_angle:
                    return 3
                else:
                    return 1
            elif abs(vx) > 0.6:
                if vx > 0:
                    return 1
                else:
                    return 3
            else:
                return 0
        else:
            if vy > 0.8 or vy < -1.5:
                return 2
            elif abs(angle - target_angle) > 0.1:
                if angle > target_angle:
                    return 3
                else:
                    return 1
            elif abs(x) > 1.5:
                if x > 0:
                    return 1
                else:
                    return 3
            else:
                return 0

    # Phase 4: Touchdown — extreme caution
    else:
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
            if abs(vy) > 0.5:
                return 2
            elif abs(angle - target_angle) > 0.1:
                if angle > target_angle:
                    return 3
                else:
                    return 1
            elif abs(vx) > 0.5:
                if vx > 0:
                    return 1
                else:
                    return 3
            else:
                return 0

    # Fallback: state derivative instability check
    if abs(dvy) > 0.6:
        return 2
    elif abs(dang) > 0.15:
        if angle > target_angle:
            return 3
        else:
            return 1
    elif abs(dvx) > 0.5:
        if vx > 0:
            return 1
        else:
            return 3
    else:
        return 0

