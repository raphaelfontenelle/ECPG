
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

    # Compute distance to target (0, 0)
    distance_to_target = (x ** 2 + y ** 2) ** 0.5
    
    # Compute movement magnitude from previous state
    dx = x - s_pre[0]
    dy = y - s_pre[1]
    movement_magnitude = (dx ** 2 + dy ** 2) ** 0.5
    
    # Dynamic thresholds based on proximity to ground and velocity
    if y < 0.2:
        # Near ground: tighter thresholds for precision
        safe_vy = 0.06
        safe_angle = 0.01
        safe_angular_vel = 0.002
        ground_distance = 0.1
        safe_vx = 0.04
        max_vy = 0.15
    else:
        # Far from ground: looser thresholds for responsiveness
        safe_vy = 0.12
        safe_angle = 0.025
        safe_angular_vel = 0.006
        ground_distance = 0.18
        safe_vx = 0.08
        max_vy = 0.3

    # Stage 1: Near Ground - Focus on Safe Landing
    if y < ground_distance:
        # Prioritize vertical speed reduction if too fast
        if abs(vy) > max_vy:
            return 2  # Fire main engine to slow down
        
        # Prioritize vertical speed reduction if still too fast
        if abs(vy) > safe_vy:
            return 2  # Fire main engine
        
        # Prioritize angle alignment
        if abs(angle) > safe_angle:
            if angle > 0:
                return 3  # Fire right engine
            else:
                return 1  # Fire left engine
        
        # Prioritize angular velocity stabilization
        if abs(angular_vel) > safe_angular_vel:
            if angular_vel > 0:
                return 3  # Fire right engine
            else:
                return 1  # Fire left engine
        
        # Stabilize with minimal vertical thrust if needed
        if abs(vy) < safe_vy * 0.5 and abs(vy) > 0.01:
            return 2  # Fire main engine to stabilize
            
        return 0  # Stable, do nothing

    # Stage 2: Far from Ground - Focus on Navigation and Stabilization
    else:
        # Prioritize vertical speed control
        if abs(vy) > 0.5:
            return 2  # Fire main engine to slow descent
        
        # Prioritize angle alignment
        if abs(angle) > 0.1:
            if angle > 0:
                return 3  # Fire right engine
            else:
                return 1  # Fire left engine
        
        # Prioritize horizontal speed control
        if abs(vx) > safe_vx:
            if vx > 0:
                return 1  # Fire left engine
            else:
                return 3  # Fire right engine
        
        # If close to target and stable, reduce vertical speed
        if distance_to_target < 0.3 and abs(vy) > safe_vy:
            return 2  # Fire main engine
        
        # If close to target and stable, align with target
        if distance_to_target < 0.15 and abs(vx) < safe_vx * 0.5:
            if abs(angle) > 0.01:
                if angle > 0:
                    return 3  # Fire right engine
                else:
                    return 1  # Fire left engine
            else:
                return 0  # Do nothing

    # Prevent oscillation using predictive feedback and last action history
    # Check if the lander is stuck or oscillating
    if abs(movement_magnitude) < 0.005:
        # If movement is minimal but orientation is off, correct
        if abs(angle) > safe_angle:
            if angle > 0:
                return 3
            else:
                return 1
        elif abs(angular_vel) > safe_angular_vel:
            if angular_vel > 0:
                return 3
            else:
                return 1
        # If still moving but oscillating, try to stabilize
        elif abs(vy) > safe_vy * 0.5:
            return 2  # Fire main engine to stabilize vertical movement
    
    # Adaptive response based on last action and current state
    # If last action was main engine and we're still falling fast, continue
    if last_action == 2 and abs(vy) > safe_vy * 1.5:
        return 2
    
    # If last action was orientation engine and we're still rotating, continue
    if (last_action == 1 or last_action == 3) and abs(angular_vel) > safe_angular_vel * 1.5:
        return last_action
    
    return 0  # Default fallback

