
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
    x_prev, y_prev, vx_prev, vy_prev, angle_prev, angular_vel_prev, leg1_prev, leg2_prev = s_pre

    # Define tighter thresholds for safety and phase transitions
    THRESH_Y_HIGH = 1.0
    THRESH_Y_LOW = 0.05
    THRESH_VY_SAFE = 0.10
    THRESH_VY_HIGH = 0.5
    THRESH_VY_CRIT = 0.15
    THRESH_VY_LATERAL = 0.4  # New: lateral velocity safety threshold
    THRESH_ANGLE = 0.20
    THRESH_ANG_VEL = 0.10
    THRESH_POS_CENTER = 0.2  # Reduced to encourage earlier centering

    # Phase-dependent weights: balanced control
    if y > 1.5:
        W_POS = 3.0
        W_VEL = 1.0
        W_ANGLE = 4.0
        W_ANG_VEL = 2.0
        W_LEG = 0.5
    elif y > 0.8:
        W_POS = 2.5
        W_VEL = 2.0
        W_ANGLE = 3.5
        W_ANG_VEL = 2.0
        W_LEG = 1.0
    else:
        W_POS = 5.0  # Increased to prioritize centering near ground
        W_VEL = 25.0  # Reduced from 50.0 for better balance
        W_ANGLE = 8.0  # Stronger angle control
        W_ANG_VEL = 5.0  # Stronger angular velocity control
        W_LEG = 2.0

    # Compute potential components
    pot_pos = W_POS * (x**2 + (y - 0.02)**2)
    if abs(x) > THRESH_POS_CENTER:
        pot_pos += W_POS * (abs(x) * 0.25)  # Earlier centering bias

    pot_vel = W_VEL * (vx**2 + vy**2)
    pot_angle = W_ANGLE * (angle**2)
    pot_ang_vel = W_ANG_VEL * (angular_vel**2)
    pot_leg = W_LEG * (1 - leg1_contact) + W_LEG * (1 - leg2_contact)

    # Compute velocity changes
    dvx = vx - vx_prev
    dvy = vy - vy_prev

    # Adaptive engine effects: linear scaling for consistent braking near ground
    base_engine_dvy = 0.7
    base_engine_dangle = 0.02
    base_side_dvx = 0.04
    base_side_dangle = 0.06
    base_side_dang_vel = 0.025

    if y > 0.8:
        engine_dvy = base_engine_dvy
        engine_dangle = base_engine_dangle
        side_dvx = base_side_dvx
        side_dangle = base_side_dangle
        side_dang_vel = base_side_dang_vel
    else:
        # Use linear scaling for smoother and more consistent descent near ground
        scale = y / 0.8
        engine_dvy = base_engine_dvy * scale
        engine_dangle = base_engine_dangle * scale
        side_dvx = base_side_dvx * scale
        side_dangle = base_side_dangle * scale
        side_dang_vel = base_side_dang_vel * scale

    # Action effects
    action_effects = [
        # Action 0: do nothing
        (0, 0, 0, 0, 0, 0),
        # Action 1: left engine → increases x, slightly increases angle, decreases angular_vel
        (side_dvx, 0, -side_dangle, -0.01, side_dang_vel, -side_dang_vel),
        # Action 2: main engine → increases y, reduces vy, small pitch
        (0, 0.0, 0.0, -engine_dvy, engine_dangle, 0.0),
        # Action 3: right engine → decreases x, slightly decreases angle, increases angular_vel
        (-side_dvx, 0, side_dangle, -0.01, -side_dang_vel, side_dang_vel)
    ]

    best_action = 0
    min_potential_change = float('inf')

    # Evaluate each action
    for action_idx in range(4):
        dx, dy, dvx_eff, dvy_eff, dangle, dang_vel = action_effects[action_idx]

        # Predict next state
        x_new = x + dx
        y_new = y + dy
        vx_new = vx + dvx_eff
        vy_new = vy + dvy_eff
        angle_new = angle + dangle
        angular_vel_new = angular_vel + dang_vel

        # Compute potential for predicted state
        pot_new_pos = W_POS * (x_new**2 + (y_new - 0.02)**2)
        if abs(x_new) > THRESH_POS_CENTER:
            pot_new_pos += W_POS * (abs(x_new) * 0.25)

        pot_new_vel = W_VEL * (vx_new**2 + vy_new**2)
        pot_new_angle = W_ANGLE * (angle_new**2)
        pot_new_ang_vel = W_ANG_VEL * (angular_vel_new**2)
        pot_new_leg = W_LEG * (1 - leg1_contact) + W_LEG * (1 - leg2_contact)

        potential_change = (pot_new_pos + pot_new_vel + pot_new_angle + pot_new_ang_vel + pot_new_leg) - \
                           (pot_pos + pot_vel + pot_angle + pot_ang_vel + pot_leg)

        # Safety override: crash prevention — more aggressive with lateral check
        if y < 0.25 and (vy > THRESH_VY_CRIT or abs(vx) > THRESH_VY_LATERAL or abs(angle) > 0.3):
            best_action = 2
            min_potential_change = potential_change
            continue

        # Check if already landed safely
        if abs(y) < 0.05 and abs(vy) < 0.1 and abs(angle) < 0.05 and abs(angular_vel) < 0.02 and leg1_contact == 1 and leg2_contact == 1:
            best_action = 0
            return 0

        # Prefer actions reducing potential
        if potential_change < min_potential_change:
            min_potential_change = potential_change
            best_action = action_idx

    # Apply phase-aware safety overrides
    if abs(vy) > THRESH_VY_HIGH:
        best_action = 2
    elif abs(angle) > THRESH_ANGLE:
        if angle > 0:
            best_action = 3
        else:
            best_action = 1
    elif abs(angular_vel) > THRESH_ANG_VEL:
        if angular_vel > 0:
            best_action = 3
        else:
            best_action = 1
    elif y < THRESH_Y_LOW and abs(vy) > 0.2:
        best_action = 2  # Terminal braking

    # Momentum-based crash anticipation — tightened
    if dvy > 0 and y < 0.25:
        best_action = 2

    # Avoid oscillations
    if last_action == 2 and vy > -0.03:
        if best_action == 2:
            best_action = 0

    # If legs are down and landing complete, do nothing
    if (leg1_contact == 1 and leg2_contact == 1) and abs(vy) < 0.1:
        return 0

    return best_action

