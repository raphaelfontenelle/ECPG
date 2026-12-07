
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

    s = np.array(s)
    s_pre = np.array(s_pre)

    # Target and thresholds
    TARGET_X = 0.0
    TARGET_Y = 0.0
    SAFE_VERTICAL_SPEED = 0.2
    SAFE_HORIZONTAL_SPEED = 0.3
    SAFE_ANGLE = 0.05
    SAFE_ANGULAR_VELOCITY = 0.1

    # Extract state
    x, y, vx, vy, angle, omega, leg1, leg2 = s
    x_pre, y_pre, vx_pre, vy_pre, angle_pre, omega_pre, leg1_pre, leg2_pre = s_pre

    # Deltas
    dx = x - x_pre
    dy = y - y_pre
    d_angle = angle - angle_pre

    # Errors
    x_err = x - TARGET_X
    y_err = y - TARGET_Y
    v_x_err = vx
    v_y_err = vy
    angle_err = angle
    omega_err = omega

    # Phase determination: now includes lateral error
    if abs(x_err) > 3.0 or abs(angle) > 0.3:  # PRE_CORRECTION: force lateral correction early
        phase = "PRE_CORRECTION"
    elif y > 15.0 or abs(vy) > 2.0:
        phase = "APPROACH"
    elif y > 5.0 or abs(vy) > 1.0:
        phase = "CORRECTION"
    elif y > 1.0 or abs(vy) > 0.5:
        phase = "DESCENT"
    else:
        phase = "TOUCHDOWN"

    # Safety: already landed stably
    if leg1 == 1.0 and leg2 == 1.0 and abs(vy) < SAFE_VERTICAL_SPEED and abs(angle) < SAFE_ANGLE and abs(omega) < SAFE_ANGULAR_VELOCITY:
        return 0

    # Safety: falling fast near ground
    if y < 1.5 and abs(vy) > SAFE_VERTICAL_SPEED * 1.5:
        return 2

    # Safety: unstable approach to ground
    if y < 0.5 and (leg1 == 0.0 or leg2 == 0.0) and (abs(vy) > SAFE_VERTICAL_SPEED * 1.2 or abs(angle) > SAFE_ANGLE * 1.5 or abs(omega) > SAFE_ANGULAR_VELOCITY * 1.5):
        if abs(angle) > SAFE_ANGLE * 1.2:
            return 3 if angle > 0 else 1
        else:
            return 2

    # Safety: very close to ground and high vertical speed
    if y < 0.2 and abs(vy) > SAFE_VERTICAL_SPEED:
        return 2  # hard brake unless angular correction needed

    # Build action candidates
    candidates = [0, 1, 2, 3]
    action_costs = []

    # Main engine thrust scaling with angle correction for better modeling
    for action in candidates:
        # Main engine (action 2)
        if action == 2:
            # Adjust thrust based on altitude and vertical speed
            thrust_scale = 1.0
            if y < 1.0 and abs(vy) > 0.8:
                thrust_scale = 2.5
            elif y < 2.0 and abs(vy) > 1.0:
                thrust_scale = 2.0
            elif y < 5.0 and abs(vy) > 1.5:
                thrust_scale = 1.6
            else:
                thrust_scale = 1.0

            # Damping to prevent overshoot
            damping_factor = 1.0 - y / 20.0 if y < 20.0 else 0.0

            # Apply main engine thrust (vertical)
            dy_sim = 1.0 * thrust_scale * (1.0 - damping_factor)
            dvy_sim = -1.0 * thrust_scale
            # Angle change due to uneven thrust distribution (simplified)
            dangle_sim = +0.01 * thrust_scale
            domega_sim = +0.01 * thrust_scale
            dx_sim = 0.0
            dvx_sim = 0.0
        # Left engine (action 1)
        elif action == 1:
            # Lateral thrust scaled by altitude and adjusted for current angle
            lateral_strength = 0.3 * (1.0 - y / 20.0) + 0.1 * abs(dx)
            # Adjust lateral force based on angle (for accuracy: thrust vector rotates with lander)
            effective_lateral_force = lateral_strength * np.cos(angle)
            dx_sim = -effective_lateral_force
            dvx_sim = -0.5 * (1.0 - y / 20.0) - 0.2 * vx
            dangle_sim = +0.03 * (1.0 - y / 20.0)
            domega_sim = +0.03 * (1.0 - y / 20.0)
            dy_sim = 0.0
            dvy_sim = 0.0
        # Right engine (action 3)
        elif action == 3:
            lateral_strength = 0.3 * (1.0 - y / 20.0) + 0.1 * abs(dx)
            effective_lateral_force = lateral_strength * np.cos(angle)
            dx_sim = +effective_lateral_force
            dvx_sim = +0.5 * (1.0 - y / 20.0) + 0.2 * vx
            dangle_sim = -0.03 * (1.0 - y / 20.0)
            domega_sim = -0.03 * (1.0 - y / 20.0)
            dy_sim = 0.0
            dvy_sim = 0.0
        else:  # action 0
            dx_sim = 0.0
            dvx_sim = 0.0
            dangle_sim = 0.0
            domega_sim = 0.0
            dy_sim = 0.0
            dvy_sim = 0.0

        # Project state
        x_proj = x + dx_sim
        y_proj = y + dy_sim
        vx_proj = vx + dvx_sim
        vy_proj = vy + dvy_sim
        angle_proj = angle + dangle_sim
        omega_proj = omega + domega_sim

        # Compute projected errors
        x_err_proj = x_proj - TARGET_X
        y_err_proj = y_proj - TARGET_Y
        v_x_err_proj = vx_proj
        v_y_err_proj = vy_proj
        angle_err_proj = angle_proj
        omega_err_proj = omega_proj

        # Safety pruning
        if y_proj < 0.0 and abs(vy_proj) > SAFE_VERTICAL_SPEED:
            continue  # would crash
        if phase == "TOUCHDOWN":
            if abs(angle_proj) > SAFE_ANGLE * 5.0 or abs(omega_proj) > SAFE_ANGULAR_VELOCITY * 4.0:
                continue
        elif phase == "PRE_CORRECTION":
            if abs(angle_proj) > SAFE_ANGLE * 3.0 or abs(omega_proj) > SAFE_ANGULAR_VELOCITY * 2.0:
                continue
        else:
            if abs(angle_proj) > SAFE_ANGLE * 3.0 or abs(omega_proj) > SAFE_ANGULAR_VELOCITY * 2.5:
                continue

        # Dynamic weights (now weighted more heavily on lateral error as altitude drops)
        if phase == "PRE_CORRECTION":
            w_pos = 0.85
            w_vel = 0.1
            w_orient = 0.05
        elif phase == "APPROACH":
            w_pos = 0.7
            w_vel = 0.2
            w_orient = 0.1
        elif phase == "CORRECTION":
            w_pos = 0.75
            w_vel = 0.2
            w_orient = 0.05
        elif phase == "DESCENT":
            w_pos = 0.8
            w_vel = 0.15
            w_orient = 0.05
        else:  # TOUCHDOWN
            w_pos = 0.9
            w_vel = 0.08
            w_orient = 0.02

        # Lateral error band: strong penalty beyond 1.0 unit
        lateral_band_penalty = 0.0
        if abs(x_err_proj) > 1.0:
            lateral_band_penalty = (abs(x_err_proj) - 1.0) * 15.0  # stronger than before

        # Drift penalty with gradient scaling and direction awareness
        drift_penalty = 0.0
        if y < 6.0:
            drift_sign = np.sign(x_err_proj) if abs(x_err_proj) > 0.1 else 0
            drift_dir = np.sign(x_err) if abs(x_err) > 0.1 else 0
            if drift_sign == -drift_dir:  # drifting toward target
                drift_penalty = abs(x_err_proj) * 0.1 * (1.0 - y / 6.0)
            else:  # drifting away
                drift_penalty = abs(x_err_proj) * 3.0 * (1.0 - y / 6.0)

        # Lateral velocity penalty near ground
        if y < 1.5 and abs(vx_proj) > SAFE_HORIZONTAL_SPEED * 0.5:
            drift_penalty += abs(vx_proj) * 3.0

        # Momentum-informed penalty for continuity (if last action was lateral and we're still drifting)
        if last_action in [1, 3] and abs(x_err) > 0.3 and y < 3.0:
            if last_action == 1 and x_err > 0:
                if action == 1:
                    drift_penalty -= 2.0  # reward continuity
                elif action == 3:
                    drift_penalty += 3.0  # penalize switching
            elif last_action == 3 and x_err < 0:
                if action == 3:
                    drift_penalty -= 2.0
                elif action == 1:
                    drift_penalty += 3.0

        # Compute cost with enhanced lateral emphasis
        cost = (
            w_pos * (x_err_proj**2 + y_err_proj**2) +
            w_vel * (v_x_err_proj**2 + v_y_err_proj**2) +
            w_orient * (angle_err_proj**2 + omega_err_proj**2) +
            drift_penalty +
            lateral_band_penalty
        )

        action_costs.append((cost, action))

    # No safe actions found
    if not action_costs:
        if abs(angle) > SAFE_ANGLE * 1.5:
            return 3 if angle > 0 else 1
        else:
            return 2

    # Sort by cost
    action_costs.sort(key=lambda x: x[0])
    best_action = action_costs[0][1]

    # Final override: if near target and very stable, do nothing
    if y < 0.15 and abs(vy) < SAFE_VERTICAL_SPEED * 0.3 and abs(angle) < SAFE_ANGLE * 0.3 and abs(omega) < SAFE_ANGULAR_VELOCITY * 0.3:
        return 0

    # Momentum-informed adjustment: enforce continuity if drifting and last action was lateral
    if last_action in [1, 3] and abs(x_err) > 0.6 and y < 1.5:
        if x_err > 0:  # drifting right
            if best_action == 1:
                return best_action
            elif best_action == 3:
                return 3 if abs(x_err) > 0.8 else best_action
        elif x_err < 0:  # drifting left
            if best_action == 3:
                return best_action
            elif best_action == 1:
                return 1 if abs(x_err) > 0.8 else best_action

    return best_action

