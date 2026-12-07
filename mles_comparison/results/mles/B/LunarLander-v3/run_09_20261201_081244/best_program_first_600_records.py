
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

    x, y, vx, vy, angle, ang_vel, leg1_contact, leg2_contact = s
    x_pre, y_pre, vx_pre, vy_pre, angle_pre, ang_vel_pre, leg1_pre, leg2_pre = s_pre

    # Tighter safe landing criteria
    SAFE_VY = 0.15
    SAFE_ANGLE = 0.10
    SAFE_ANG_VEL = 0.05
    SAFE_HEIGHT = 0.5

    # Check if already landed safely
    if (abs(vy) < SAFE_VY and abs(angle) < SAFE_ANGLE and
        abs(ang_vel) < SAFE_ANG_VEL and y < SAFE_HEIGHT and
        leg1_contact == 1 and leg2_contact == 1):
        return 0

    dt = 0.1  # time step

    # Dynamic weights: more aggressive near ground
    max_height = 3.0
    norm_alt = y / max_height if max_height > 0 else 0.0
    dist_weight = 2.0 * (1.0 - norm_alt) + 1.0 * norm_alt
    vel_weight = 1.0 + 1.5 * norm_alt  # increased from 0.5 to 1.5
    angle_weight = 1.5 + 0.75 * np.tanh(4.0 * abs(angle))  # reduced from 1.5 to 0.75

    # Ground penalty: now increases with descent speed (reversed from exponential decay)
    ground_penalty_base = 4.0
    ground_proximity_penalty = 0.0
    if y < 1.0 and vy > 0.1:
        penalty_factor = np.exp(vy * 2.0)  # penalty grows with vy
        ground_proximity_penalty = (1.0 - y) * ground_penalty_base * penalty_factor
        ground_proximity_penalty = min(ground_proximity_penalty, 12.0)  # higher cap

    # Compute potential: add horizontal position error term
    dist_to_target = x**2 + y**2
    vel_penalty = (vx**2 + vy**2) * vel_weight
    angle_penalty = (angle**2 + ang_vel**2) * angle_weight
    potential = dist_to_target + vel_penalty + angle_penalty + ground_proximity_penalty

    # Action effects with larger main engine thrust and orientation-sensitive effect
    action_effects = {
        0: (x, y, vx, vy, angle, ang_vel),
        1: (x - 0.03, y, vx - 0.03, vy, angle + 0.03, ang_vel + 0.03),  # left engine
        2: (x, y + 0.10, vx, vy + 0.10, angle, ang_vel * 0.8),  # main engine (larger thrust)
        3: (x + 0.03, y, vx + 0.03, vy, angle - 0.03, ang_vel - 0.03),  # right engine
    }

    # Apply orientation-sensitive thrust to main engine
    if 2 in action_effects:
        thrust_x = 0.10 * -np.sin(angle)
        thrust_y = 0.10 * np.cos(angle)
        action_effects[2] = (x + thrust_x, y + thrust_y, vx, vy + thrust_y, angle, ang_vel * 0.8)

    best_action = 0
    best_potential = float('inf')

    for action, (fx, fy, fvx, fvy, fangle, fang_vel) in action_effects.items():
        # Apply stronger gravity (only if engine not firing)
        if action != 2:
            fvy -= 0.02 * dt  # increased gravity
        # Apply drag
        drag = 0.015 * np.maximum(0.0, abs(fvx))
        fvx -= np.sign(fvx) * drag * dt
        drag = 0.015 * np.maximum(0.0, abs(fvy))
        fvy -= np.sign(fvy) * drag * dt

        # Update position and angle
        fy += fvy * dt
        fx += fvx * dt
        fangle += fang_vel * dt

        # Clamp y to prevent sub-ground
        if fy < 0:
            fy = 0
            fvy = 0

        # Compute new potential
        new_dist = fx**2 + fy**2
        new_vel = fvx**2 + fvy**2
        new_angle = fangle**2 + fang_vel**2
        new_ground_penalty = 0.0
        if fy < 1.0 and fvy > 0.1:
            penalty_factor = np.exp(fvy * 2.0)
            new_ground_penalty = (1.0 - fy) * ground_penalty_base * penalty_factor
            new_ground_penalty = min(new_ground_penalty, 12.0)

        new_potential = new_dist + new_vel * vel_weight + new_angle * angle_weight + new_ground_penalty

        # Smooth transition penalty
        if action == 1 and last_action == 3 and fvx > 0.0:
            new_potential += 0.3
        elif action == 3 and last_action == 1 and fvx < 0.0:
            new_potential += 0.3
        elif action == 2 and last_action in [1, 3] and fvy > 0.0:
            new_potential -= 0.2

        # Bonus for near-landing state
        if fy < 0.3 and abs(fvy) < 0.3 and abs(fangle) < 0.15 and abs(fang_vel) < 0.03:
            new_potential *= 0.70

        # Penalty for imminent crash
        if fy < 0 and fvy < -0.4:
            new_potential *= 1.8

        # Horizontal correction priority
        if abs(fx) > 1.0 and abs(fvy) < 0.5:
            if fx < 0:
                new_potential -= 0.25 if action == 1 else 0.0
            else:
                new_potential -= 0.25 if action == 3 else 0.0

        if new_potential < best_potential:
            best_potential = new_potential
            best_action = action

    # Enhanced fallback: trigger earlier and more aggressively
    if best_action == 0 and vy > 0.2 and y < 3.0:
        return 2

    return best_action

