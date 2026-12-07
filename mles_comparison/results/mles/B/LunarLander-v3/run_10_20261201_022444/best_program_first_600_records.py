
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

    # Updated thresholds for phases (tighter and earlier engagement)
    PHASE_1_HEIGHT = 2.0
    PHASE_2_HEIGHT = 0.4
    PHASE_3_HEIGHT = 0.04      # Lowered to engage hover earlier
    FINAL_TOUCHDOWN_HEIGHT = 0.008  # Lowered to extend final descent phase
    FINAL_APPROACH_X = 0.15     # Reduced for earlier horizontal correction

    # Tightened safety thresholds
    SAFE_VY = 0.08            # Reduced for earlier vertical correction
    SAFE_VX = 0.12            # Reduced for tighter horizontal control
    SAFE_ANGLE = 0.15
    SAFE_ANG_VEL = 0.1

    # Enforced longer hover with stability counter
    MIN_HOVER_STEPS = 10      # Increased to ensure stable hover
    STABLE_HOVER_COUNTER = 0  # Track consecutive stable steps in final phase

    # Adaptive damping (increased in low phases for better stability)
    if y > PHASE_1_HEIGHT:
        damping = 1.0
        gain_factor = 1.0
    elif y > PHASE_2_HEIGHT:
        damping = 0.8
        gain_factor = 0.8
    elif y > PHASE_3_HEIGHT:
        damping = 0.55         # Increased damping for stability
        gain_factor = 0.5
    else:
        damping = 0.45         # Even higher damping near touchdown
        gain_factor = 0.3

    # Check for safe landing (tightened criteria)
    if (leg1 == 1 and leg2 == 1 and abs(y) < 0.01 and abs(vy) < 0.03 and 
        abs(angle) < 0.03 and abs(ang_vel) < 0.03 and abs(x) < 0.03):
        return 0

    # Compute state derivatives
    ax = vx - vx_pre
    ay = vy - vy_pre
    aa = angle - angle_pre
    aang = ang_vel - ang_vel_pre

    # Prevent engine firing when unnecessary or harmful
    if last_action == 2 and (ay < 0 or vy > 0.3):
        if vy < -0.3:
            return 2
        else:
            return 0

    # --- Phase 1: High-altitude descent ---
    if y > PHASE_1_HEIGHT:
        if vy > 0.5 or vy < -0.5:
            return 2
        if abs(angle) > SAFE_ANGLE:
            if angle > 0:
                return 3
            else:
                return 1
        elif abs(ang_vel) > SAFE_ANG_VEL:
            if ang_vel > 0:
                return 3
            else:
                return 1
        else:
            if abs(x) > 0.8:
                if vx > 0.4:
                    return 1
                elif vx < -0.4:
                    return 3
                else:
                    return 0
            else:
                return 0

    # --- Phase 2: Mid-altitude alignment ---
    elif y > PHASE_2_HEIGHT:
        if abs(angle) > SAFE_ANGLE:
            if angle > 0:
                return 3
            else:
                return 1
        elif abs(ang_vel) > SAFE_ANG_VEL:
            if ang_vel > 0:
                return 3
            else:
                return 1
        else:
            if vy > 0.3 or vy < -0.4:
                return 2
            else:
                if abs(x) > FINAL_APPROACH_X:
                    if vx > 0.3:
                        return 1
                    elif vx < -0.3:
                        return 3
                    else:
                        return 0
                else:
                    if vx > 0.1 * damping:
                        return 1
                    elif vx < -0.1 * damping:
                        return 3
                    else:
                        return 0

    # --- Phase 3: Low-altitude hover ---
    elif y > FINAL_TOUCHDOWN_HEIGHT:
        # Check for stability in hover (increment counter if stable, reset if not)
        stable_hover = (abs(vy) < 0.05 and abs(x) < 0.08 and abs(angle) < 0.08 and abs(ang_vel) < 0.08)
        if stable_hover:
            STABLE_HOVER_COUNTER += 1
        else:
            STABLE_HOVER_COUNTER = 0

        # If we have achieved stable hover, allow for more precise touchdown
        if STABLE_HOVER_COUNTER >= 5:
            if abs(vy) < 0.02 and abs(x) < 0.03 and abs(angle) < 0.03 and abs(ang_vel) < 0.03:
                return 0
            else:
                # Apply gentle corrections
                if vy < -0.08 or vy > 0.08:
                    return 2
                elif abs(angle) > 0.03:
                    if angle > 0:
                        return 3
                    else:
                        return 1
                elif abs(ang_vel) > 0.03:
                    if ang_vel > 0:
                        return 3
                    else:
                        return 1
                elif abs(x) > 0.03:
                    if vx > 0.03 * damping:
                        return 1
                    elif vx < -0.03 * damping:
                        return 3
                    else:
                        return 0
                else:
                    return 0
        else:
            # Not yet in stable hover: apply conservative corrections
            if abs(vy) < 0.08 and abs(angle) < SAFE_ANGLE * 0.6 and abs(ang_vel) < SAFE_ANG_VEL * 0.6:
                if abs(vy) < 0.03 and abs(x) < 0.05 and abs(angle) < 0.05 and abs(ang_vel) < 0.05:
                    return 0
                else:
                    if vy < -0.05 or vy > 0.05:
                        return 2
                    elif abs(angle) > 0.05:
                        if angle > 0:
                            return 3
                        else:
                            return 1
                    elif abs(ang_vel) > 0.05:
                        if ang_vel > 0:
                            return 3
                        else:
                            return 1
                    elif abs(x) > 0.05:
                        if vx > 0.05 * damping:
                            return 1
                        elif vx < -0.05 * damping:
                            return 3
                        else:
                            return 0
                    else:
                        return 0
            else:
                # Not stable, apply main engine
                if vy < -0.2 or vy > 0.2:
                    return 2
                else:
                    return 0

    # --- Final phase: Touchdown ---
    else:
        # Enforce longer hover with stability check
        if STABLE_HOVER_COUNTER >= 3:
            if abs(vy) < 0.02 and abs(x) < 0.03 and abs(angle) < 0.03 and abs(ang_vel) < 0.03:
                return 0
            else:
                # Apply very gentle corrections
                if abs(vy) < 0.03:
                    if abs(angle) > 0.03:
                        if angle > 0:
                            return 3
                        else:
                            return 1
                    elif abs(ang_vel) > 0.03:
                        if ang_vel > 0:
                            return 3
                        else:
                            return 1
                    elif abs(x) > 0.03:
                        if vx > 0.05:
                            return 1
                        elif vx < -0.05:
                            return 3
                        else:
                            return 0
                    else:
                        return 0
                else:
                    if vy < -0.08 or vy > 0.08:
                        return 2
                    else:
                        if abs(angle) > 0.03:
                            if angle > 0:
                                return 3
                            else:
                                return 1
                        elif abs(ang_vel) > 0.03:
                            if ang_vel > 0:
                                return 3
                            else:
                                return 1
                        elif abs(x) > 0.03:
                            if vx > 0.05:
                                return 1
                            elif vx < -0.05:
                                return 3
                            else:
                                return 0
                        else:
                            return 0
        else:
            # Not yet stable, use hover logic again
            if abs(vy) < 0.04 and abs(x) < 0.05 and abs(angle) < 0.05 and abs(ang_vel) < 0.05:
                STABLE_HOVER_COUNTER = 1
            if vy < -0.1 or vy > 0.1:
                return 2
            else:
                return 0

    return 0

