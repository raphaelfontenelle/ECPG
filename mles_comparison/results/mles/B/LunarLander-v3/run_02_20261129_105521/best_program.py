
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

    # Target and safety thresholds
    TARGET_X = 0.0
    TARGET_Y = 0.0
    SAFE_VERTICAL_SPEED = 0.15
    SAFE_HORIZONTAL_SPEED = 0.1
    SAFE_ANGLE = 0.03
    SAFE_ANGULAR_VELOCITY = 0.05

    # Extract state
    x, y, vx, vy, angle, omega, leg1, leg2 = s
    x_pre, y_pre, vx_pre, vy_pre, angle_pre, omega_pre, leg1_pre, leg2_pre = s_pre

    # Compute deltas (used for damping feedback)
    dx = x - x_pre
    dy = y - y_pre
    d_angle = angle - angle_pre

    # Compute errors
    x_err = x - TARGET_X
    y_err = y - TARGET_Y
    v_x_err = vx
    v_y_err = vy
    angle_err = angle
    omega_err = omega

    # Define zones based on altitude and velocity
    if y > 12.0 or abs(vy) > 2.0:
        zone = "APPROACH"
    elif y > 4.0 or abs(vy) > 1.0:
        zone = "CORRECTION"
    elif y > 0.8 or abs(vy) > 0.6:
        zone = "DESCENT"
    else:
        zone = "TOUCHDOWN"

    # Safety: already landed
    if leg1 == 1.0 and leg2 == 1.0 and abs(vy) < SAFE_VERTICAL_SPEED and abs(angle) < SAFE_ANGLE and abs(omega) < SAFE_ANGULAR_VELOCITY:
        return 0

    # Safety: falling fast near ground
    if y < 1.0 and abs(vy) > SAFE_VERTICAL_SPEED * 2.0:
        return 2

    # Safety: unstable near ground
    if y < 0.4 and (leg1 == 0.0 or leg2 == 0.0) and (abs(vy) > SAFE_VERTICAL_SPEED * 1.2 or abs(angle) > SAFE_ANGLE * 2.0 or abs(omega) > SAFE_ANGULAR_VELOCITY * 2.0):
        if abs(angle) > SAFE_ANGLE * 1.5:
            return 3 if angle > 0 else 1
        else:
            return 2

    # Safety: very close to ground with high vertical speed
    if y < 0.15 and abs(vy) > SAFE_VERTICAL_SPEED:
        return 2

    # Define viscous damping constants (adjust per zone)
    if zone == "APPROACH":
        k_x_damp = 0.1
        k_y_damp = 0.05
        k_ang_damp = 0.02
        k_vel_damp = 0.05
        k_force_gain = 1.0
    elif zone == "CORRECTION":
        k_x_damp = 0.2
        k_y_damp = 0.1
        k_ang_damp = 0.05
        k_vel_damp = 0.1
        k_force_gain = 1.5
    elif zone == "DESCENT":
        k_x_damp = 0.3
        k_y_damp = 0.15
        k_ang_damp = 0.1
        k_vel_damp = 0.2
        k_force_gain = 2.0
    else:  # TOUCHDOWN
        k_x_damp = 0.5
        k_y_damp = 0.3
        k_ang_damp = 0.2
        k_vel_damp = 0.3
        k_force_gain = 3.0

    # Compute desired velocity (proportional + derivative damping)
    # Goal: land with zero velocity at (0,0), upright, stable
    vx_desired = -k_x_damp * x_err - k_vel_damp * vx
    vy_desired = -k_y_damp * y_err - k_vel_damp * vy
    omega_desired = -k_ang_damp * angle_err - k_vel_damp * omega

    # Compute control inputs (forces/torques) based on error and desired acceleration
    # We assume that each action produces a "force" in a direction; we'll map these to action choices

    # Force needed to achieve desired acceleration (simplified)
    # For lateral: left/right engine -> horizontal force
    # For vertical: main engine -> vertical force
    # For orientation: left/right engine -> torque (angle correction)

    # Desired horizontal force (from left/right engines)
    f_x_desired = (vx_desired - vx) * 2.0  # scaling factor for responsiveness

    # Desired vertical force (from main engine)
    f_y_desired = (vy_desired - vy) * 1.0

    # Desired angular correction (torque)
    tau_desired = omega_desired * 1.0

    # Thresholds for control action
    f_x_threshold = 0.2
    f_y_threshold = 0.3
    tau_threshold = 0.05

    # Determine which action to take based on the desired forces
    # Action 0: do nothing
    # Action 1: left engine (negative horizontal force, positive torque)
    # Action 2: main engine (positive vertical force)
    # Action 3: right engine (positive horizontal force, negative torque)

    if abs(f_y_desired) > f_y_threshold:
        # Need vertical thrust
        if f_y_desired > 0:  # need to decelerate or go up
            return 2
        else:
            # If falling fast, brake; if not, let gravity do work (do nothing)
            if vy < -0.1:  # falling
                return 2
            else:
                return 0

    if abs(tau_desired) > tau_threshold:
        # Need angular correction
        if tau_desired > 0:  # need to rotate counterclockwise (left)
            return 1
        else:  # need to rotate clockwise (right)
            return 3

    if abs(f_x_desired) > f_x_threshold:
        # Need horizontal correction
        if f_x_desired > 0:  # need to move right
            return 3
        else:  # need to move left
            return 1

    # If no action needed, but we're still drifting slightly, consider momentum continuity
    # If last action was lateral and we’re still off-target, continue the same lateral action
    if last_action in [1, 3] and abs(x_err) > 0.3 and y < 3.0:
        if last_action == 1 and x_err > 0:
            return 1  # continue left
        elif last_action == 3 and x_err < 0:
            return 3  # continue right
        else:
            # If last action was left but we’re now drifting left (opposite), switch to right?
            # But that’s a break in continuity, so only if very urgent
            if last_action == 1 and x_err < -0.5:
                return 3
            elif last_action == 3 and x_err > 0.5:
                return 1

    # Final override: if very close to target and stable, do nothing
    if y < 0.1 and abs(vy) < SAFE_VERTICAL_SPEED * 0.2 and abs(angle) < SAFE_ANGLE * 0.2 and abs(omega) < SAFE_ANGULAR_VELOCITY * 0.2:
        return 0

    # Default: do nothing if no force required
    return 0

