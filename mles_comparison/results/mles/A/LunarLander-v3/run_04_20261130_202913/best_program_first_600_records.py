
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

    # If already landed, do nothing
    if leg1_contact == 1 and leg2_contact == 1:
        return 0

    # Use previous state for better prediction and control
    px, py, pvx, pvy, pangle, pangular_vel, pleg1_contact, pleg2_contact = s_pre

    # Predict next state using physics model with thrust effects
    dt = 0.2  # Reduced time step for better prediction
    predicted_x = x + vx * dt
    predicted_y = y + vy * dt
    predicted_vx = vx
    predicted_vy = vy - 0.2 * dt  # Slightly reduced gravity for better control
    predicted_angle = angle + angular_vel * dt
    predicted_angular_vel = angular_vel

    # Target landing point
    target_x, target_y = 0.0, 0.0

    # Compute distance to target
    dx = target_x - predicted_x
    dy = target_y - predicted_y
    dist_to_target = (dx**2 + dy**2)**0.5

    # Compute error metrics for decision making
    vy_target = -0.15  # Target vertical velocity
    angle_target = 0.0  # Target angle
    
    vy_error = vy_target - predicted_vy
    angle_error = angle_target - predicted_angle

    # Calculate adaptive weights based on proximity and error magnitudes
    proximity_weight = max(0.1, 1.0 - dist_to_target / 2.0)
    velocity_weight = max(0.1, 1.0 - abs(predicted_vy) / 0.5)
    angle_weight = max(0.1, 1.0 - abs(predicted_angle) / 0.5)
    
    # PID gains (tuned for better stability)
    Kp_angle = 1.5
    Ki_angle = 0.1
    Kd_angle = 0.5
    Kp_vy = 2.0
    Ki_vy = 0.2
    Kd_vy = 0.3

    # Compute control signals using PID
    # Angle control
    angle_control = Kp_angle * angle_error + Kd_angle * (-angular_vel)  # Derivative term on angular velocity
    
    # Vertical velocity control
    vy_control = Kp_vy * vy_error + Kd_vy * (-vy)  # Derivative term on vertical velocity
    
    # Normalize control signals
    angle_control = max(-1.0, min(1.0, angle_control))
    vy_control = max(-1.0, min(1.0, vy_control))
    
    # Phase 1: High-priority stabilization (angle)
    if abs(angle_error) > 0.1:
        # Use PD control for angle stabilization
        if angle_control > 0.1:
            return 1  # Fire left engine
        elif angle_control < -0.1:
            return 3  # Fire right engine
        else:
            return 0  # Do nothing

    # Phase 2: Vertical speed control
    if abs(vy_error) > 0.08 and predicted_y < 1.0:
        # Adjust vertical velocity using main engine
        if vy_control > 0.1:
            return 2  # Fire main engine to reduce vertical speed
        else:
            return 0  # Do nothing

    # Phase 3: Horizontal position control
    if abs(dx) > 0.05 and abs(predicted_vx) > 0.05:
        # Adjust horizontal position
        if dx > 0:
            return 3  # Fire right engine
        else:
            return 1  # Fire left engine

    # Phase 4: Final approach and stabilization
    if predicted_y < 0.2 and abs(predicted_vy) < 0.2 and abs(angle) < 0.08:
        # Prepare for landing by stabilizing
        if abs(angular_vel) > 0.03:
            # Adjust angular velocity
            if angular_vel > 0:
                return 1  # Fire left engine to slow down rotation
            else:
                return 3  # Fire right engine to slow down rotation
        elif leg1_contact == 0 or leg2_contact == 0:
            # Deploy legs by firing main engine briefly
            return 2

    # Phase 5: Fine-tuning for safe landing
    if predicted_y < 0.05 and abs(predicted_vy) < 0.05 and abs(angle) < 0.02:
        # Final fine adjustment
        if abs(angular_vel) > 0.01:
            # Adjust angular velocity
            if angular_vel > 0:
                return 1  # Fire left engine to slow down rotation
            else:
                return 3  # Fire right engine to slow down rotation
        else:
            # Land safely
            return 0

    # Default action - maintain current state
    return 0

