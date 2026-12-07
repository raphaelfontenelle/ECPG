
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
    SAFE_VY = 0.05      # Tighter to ensure very soft landing
    SAFE_ANGLE = 0.03   # Tighter for stability
    SAFE_W = 0.03       # Tighter to reduce oscillation
    SAFE_X = 0.03       # Tighter for on-target landing
    SAFE_VX = 0.03      # Tighter for horizontal damping

    # Dead zones that adapt with altitude (larger scaling for earlier correction)
    DEAD_ZONE_X = 0.08 * s[1] if s[1] > 0.2 else 0.04
    DEAD_ZONE_VX = 0.03 * s[1] if s[1] > 0.2 else 0.015
    DEAD_ZONE_ANGLE = 0.08 * s[1] if s[1] > 0.2 else 0.04
    DEAD_ZONE_W = 0.05 * s[1] if s[1] > 0.2 else 0.025

    # Check if already landed safely
    if s[6] == 1 and s[7] == 1 and abs(s[4]) < SAFE_ANGLE and abs(s[5]) < SAFE_W and abs(s[3]) < SAFE_VY:
        return 0

    # Compute state trends
    if s_pre is not None:
        delta_x = s[0] - s_pre[0]
        delta_vx = s[2] - s_pre[2]
        delta_vy = s[3] - s_pre[3]
        delta_angle = s[4] - s_pre[4]
    else:
        delta_x = 0
        delta_vx = 0
        delta_vy = 0
        delta_angle = 0

    # Phase 1: High Altitude (y > 0.9) — prioritize horizontal and angle correction
    if s[1] > 0.9:
        if abs(s[5]) > 0.1:
            if s[5] > 0:
                return 3
            else:
                return 1
        elif abs(s[2]) > 0.2 or abs(s[0]) > 0.6 or delta_x > 0.03:
            if s[0] > 0 or s[2] > 0 or delta_vx > 0.01:
                return 1
            else:
                return 3
        else:
            return 0

    # Phase 2: Mid-Altitude (0.7 < y <= 0.9) — start damping vertical, balance horizontal and angular
    elif s[1] > 0.7:
        if abs(s[3]) > 0.5:
            return 2
        elif abs(s[5]) > 0.1:
            if s[5] > 0:
                return 3
            else:
                return 1
        elif abs(s[0]) > 0.4 or abs(s[2]) > 0.15 or delta_x > 0.02:
            if s[0] > 0 or s[2] > 0 or delta_vx > 0.01:
                return 1
            else:
                return 3
        else:
            return 0

    # Phase 3: Low Altitude (y <= 0.7) — precision landing with dynamic damping
    else:
        # Dead zone: if close to target, do nothing
        if (abs(s[0]) < DEAD_ZONE_X and abs(s[2]) < DEAD_ZONE_VX and 
            abs(s[4]) < DEAD_ZONE_ANGLE and abs(s[5]) < DEAD_ZONE_W):
            return 0

        # Final approach window: y < 0.2 — apply very damped, proportional control
        if s[1] < 0.2:
            # Apply strong damping for vertical velocity
            if abs(s[3]) > SAFE_VY * 2.0:
                return 2
            # Apply proportional horizontal correction
            elif abs(s[0]) > SAFE_X:
                if s[0] > 0 or s[2] > 0.02 or delta_x > 0.01:
                    return 1
                else:
                    return 3
            # Apply proportional horizontal velocity correction
            elif abs(s[2]) > SAFE_VX:
                if s[2] > 0:
                    return 1
                else:
                    return 3
            # Apply damped angular correction
            elif abs(s[5]) > SAFE_W:
                if s[5] > 0:
                    return 3
                else:
                    return 1
            else:
                return 0

        # Lower Low-Altitude: 0.2 <= y <= 0.7 — moderate damping with stronger angular focus
        else:
            if abs(s[3]) > 0.4:
                return 2
            elif abs(s[5]) > 0.08:  # Tighter than before
                if s[5] > 0:
                    return 3
                else:
                    return 1
            elif abs(s[0]) > 0.3 or abs(s[2]) > 0.1 or delta_x > 0.02:
                if s[0] > 0 or s[2] > 0 or delta_vx > 0.01:
                    return 1
                else:
                    return 3
            else:
                return 0

    return 0

