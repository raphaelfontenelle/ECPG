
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
    import numpy as np

    s = np.array(s, dtype=float)
    s_pre = np.array(s_pre, dtype=float)

    # Safe landing thresholds
    SAFE_HEIGHT = 0.1
    SAFE_VY = 0.1  # Reduced for softer landing
    SAFE_VX = 0.3
    SAFE_ANGLE = 0.05
    SAFE_ANGULAR_VEL = 0.05
    SAFE_LEG_CONTACT = 1.0

    x, y, vx, vy, angle, ang_vel, leg1, leg2 = s

    # Immediate safe landing check
    if leg1 == SAFE_LEG_CONTACT and leg2 == SAFE_LEG_CONTACT and \
       abs(vy) < SAFE_VY and abs(vx) < SAFE_VX and \
       abs(angle) < SAFE_ANGLE and abs(ang_vel) < SAFE_ANGULAR_VEL:
        return 0

    # Define target
    target = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0])

    # Compute smoothed gradients (robust to noise)
    delta = s - s_pre
    grad_x = np.clip(delta[0], -0.5, 0.5)
    grad_y = np.clip(delta[1], -0.5, 0.5)
    grad_vx = np.clip(delta[2], -0.5, 0.5)
    grad_vy = np.clip(delta[3], -0.5, 0.5)
    grad_angle = np.clip(delta[4], -0.5, 0.5)
    grad_ang_vel = np.clip(delta[5], -0.5, 0.5)

    # Compute state errors
    err_x = x
    err_y = y
    err_vx = vx
    err_vy = vy
    err_angle = angle
    err_ang_vel = ang_vel

    # Normalize errors for comparison
    norm_err_x = err_x / (1.0 + abs(err_x)) if abs(err_x) > 1e-4 else 0.0
    norm_err_y = err_y / (1.0 + abs(err_y)) if abs(err_y) > 1e-4 else 0.0
    norm_err_vx = err_vx / (1.0 + abs(err_vx)) if abs(err_vx) > 1e-4 else 0.0
    norm_err_vy = err_vy / (1.0 + abs(err_vy)) if abs(err_vy) > 1e-4 else 0.0
    norm_err_angle = err_angle / (1.0 + abs(err_angle)) if abs(err_angle) > 1e-4 else 0.0
    norm_err_ang_vel = err_ang_vel / (1.0 + abs(err_ang_vel)) if abs(err_ang_vel) > 1e-4 else 0.0

    # Dynamic weights: higher weight if error is large AND gradient is small
    weights = np.array([
        1.0 + 0.5 * abs(norm_err_x) / (1.0 + grad_x),  # x
        1.0 + 0.5 * abs(norm_err_vx) / (1.0 + grad_vx), # vx
        1.0 + 0.5 * abs(norm_err_y) / (1.0 + grad_y),   # y
        1.0 + 0.5 * abs(norm_err_vy) / (1.0 + grad_vy), # vy
        1.0 + 0.5 * abs(norm_err_angle) / (1.0 + grad_angle), # angle
        1.0 + 0.5 * abs(norm_err_ang_vel) / (1.0 + grad_ang_vel), # ang_vel
    ])

    # Phase-aware weights with sharper boundaries
    if y > 3.0:
        # Approach phase: focus on horizontal alignment
        weights[0] *= 4.0
        weights[1] *= 3.0
    elif y > 0.5:
        # Descent phase: focus on vertical control
        weights[2] *= 3.5
        weights[3] *= 5.0
    else:
        # Final touchdown phase: maximum stability priority
        weights[0] *= 2.0
        weights[1] *= 1.5
        weights[2] *= 5.0
        weights[3] *= 8.0
        weights[4] *= 8.0
        weights[5] *= 8.0

    # Action effects: physics-informed, fine-tuned for smooth control
    action_effects = np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],        # 0 - no action
        [0.0, 0.0, 0.0, 0.0, 0.12, -0.20],      # 1 - left engine
        [0.0, 0.0, -0.3, -0.7, 0.0, 0.0],       # 2 - main engine (stronger for safety)
        [0.0, 0.0, 0.0, 0.0, -0.12, 0.20],      # 3 - right engine
    ])

    # Project next state error for each action
    projected_errors = np.zeros((4, 6))
    for i in range(4):
        projected_errors[i] = np.array([err_x, err_vx, err_y, err_vy, err_angle, err_ang_vel]) - action_effects[i]

    # Compute weighted sum of squared errors
    weighted_errors = np.square(projected_errors) * weights
    action_costs = np.sum(weighted_errors, axis=1)

    # PRIORITY 1: IMMINENT CRASH SAFETY (override)
    # Projected state after action
    for i in range(4):
        proj_y = y + action_effects[i][3]  # projected y after action
        proj_vy = vy + action_effects[i][3]  # projected vy after action
        proj_ang = angle + action_effects[i][4]  # projected angle
        proj_ang_vel = ang_vel + action_effects[i][5]  # projected ang_vel

        # Check for crash: low height + high downward velocity + unstable angle
        if proj_y < SAFE_HEIGHT * 1.5 and proj_vy > SAFE_VY * 0.8 and abs(proj_ang) > SAFE_ANGLE * 0.8:
            # Force main engine if not already chosen
            if i != 2:
                action_costs[i] += 100.0  # Heavy penalty for actions that cause crash
            else:
                action_costs[i] = 0.0  # Main engine is safe

    # PRIORITY 2: FINAL DESCENT SAFETY (near ground)
    if y < SAFE_HEIGHT * 3.0:  # Closer to ground
        # Add safety margin: force main engine if vy is too high
        safety_margin = (SAFE_HEIGHT * 3.0 - y) * 0.5  # Larger near ground
        if vy > SAFE_VY * 0.5:
            # Main engine must be preferred
            action_costs[0] += 20.0
            action_costs[1] += 15.0
            action_costs[3] += 15.0
            action_costs[2] = min(action_costs[2], 0.1)  # Force main engine

    # PRIORITY 3: ANGULAR STABILITY (prevent tipping)
    if abs(angle) > SAFE_ANGLE * 1.5:
        # Prefer the engine that corrects angle
        if angle > 0:
            action_costs[0] += 10.0
            action_costs[1] += 2.0
            action_costs[2] += 3.0
            action_costs[3] = min(action_costs[3], 1.0)
        else:
            action_costs[0] += 10.0
            action_costs[3] += 2.0
            action_costs[2] += 3.0
            action_costs[1] = min(action_costs[1], 1.0)

    # Momentum continuity: discourage switching from main to lateral
    if last_action == 2:
        action_costs[1] += 0.5
        action_costs[3] += 0.5

    # Context-sensitive penalty for lateral engines: allow near target if needed for angle
    if abs(x) < 1.5 and abs(angle) < SAFE_ANGLE * 2.0:
        # If angle is relatively stable, penalize lateral engines to avoid drifting
        action_costs[1] += 1.0
        action_costs[3] += 1.0
    else:
        # If angle is unstable, allow lateral engines for correction
        pass

    # Final safety check: very close to ground and vy not small
    if y < SAFE_HEIGHT * 1.2 and abs(vy) > SAFE_VY * 0.3:
        action_costs[2] = min(action_costs[2], 0.01)  # Strongly force main engine

    # Select action with minimum cost
    best_action = np.argmin(action_costs)

    return best_action

