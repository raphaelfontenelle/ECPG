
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

    # Check if legs are in contact
    legs_in_contact = (leg1_contact == 1 and leg2_contact == 1)
    
    # If legs are in contact, stabilize and prepare for touchdown
    if legs_in_contact:
        # Stabilize angular velocity
        if abs(angular_vel) > 0.01:
            return 1 if angular_vel > 0 else 3
        # Reduce vertical speed for gentle landing
        elif abs(vy) > 0.01:
            return 2
        else:
            return 0

    # Prediction parameters
    dt = 0.01
    gravity = 0.015
    thrust = 0.02
    
    # Determine if near ground
    near_ground = y < 0.8
    
    # Adaptive thresholds based on proximity to ground (optimized)
    threshold_vy = 0.12 if near_ground else 0.45
    threshold_angle = 0.015 if near_ground else 0.06
    threshold_angular_vel = 0.015 if near_ground else 0.06
    threshold_x = 0.04 if near_ground else 0.1
    
    # Safety-critical actions first
    if near_ground:
        # Reduce vertical speed
        if abs(vy) > threshold_vy:
            return 2
        
        # Adjust angle
        if abs(angle) > threshold_angle:
            return 3 if angle > 0 else 1
            
        # Reduce angular velocity
        if abs(angular_vel) > threshold_angular_vel:
            return 1 if angular_vel > 0 else 3
            
        # Correct horizontal position
        if abs(x) > threshold_x:
            return 1 if x > 0 else 3
            
        # Gentle touchdown
        if abs(vy) < 0.02 and abs(angle) < 0.003:
            return 2
            
        return 0
    
    # Mid-air control
    # Reduce vertical speed
    if abs(vy) > 0.45:
        return 2
    
    # Adjust angle
    if abs(angle) > threshold_angle:
        return 3 if angle > 0 else 1
    
    # Reduce angular velocity
    if abs(angular_vel) > threshold_angular_vel:
        return 1 if angular_vel > 0 else 3
    
    # Correct horizontal position
    if abs(x) > 0.1:
        return 1 if x > 0 else 3
    
    # Predict next state for each action
    # Do nothing
    predicted_y = y + vy * dt - 0.5 * gravity * dt * dt
    predicted_vy = vy - gravity * dt
    predicted_x = x + vx * dt
    predicted_angle = angle + angular_vel * dt
    predicted_angular_vel = angular_vel
    
    # Cost function weights (optimized)
    W_vy = 1.2
    W_angle = 0.9
    W_vx = 0.2
    W_angular_vel = 0.4
    
    costs = [float('inf')] * 4
    
    # Do nothing
    cost = (W_vy * abs(predicted_vy) +
            W_angle * abs(predicted_angle) +
            W_vx * abs(predicted_x) +
            W_angular_vel * abs(predicted_angular_vel))
    costs[0] = cost
    
    # Left engine
    new_angle = angle + 0.01 * dt
    new_angular_vel = angular_vel + 0.01
    cost = (W_vy * abs(predicted_vy) +
            W_angle * abs(new_angle) +
            W_vx * abs(predicted_x) +
            W_angular_vel * abs(new_angular_vel))
    costs[1] = cost
    
    # Main engine
    new_vy = vy - thrust * dt
    cost = (W_vy * abs(new_vy) +
            W_angle * abs(predicted_angle) +
            W_vx * abs(predicted_x) +
            W_angular_vel * abs(predicted_angular_vel))
    costs[2] = cost
    
    # Right engine
    new_angle = angle - 0.01 * dt
    new_angular_vel = angular_vel - 0.01
    cost = (W_vy * abs(predicted_vy) +
            W_angle * abs(new_angle) +
            W_vx * abs(predicted_x) +
            W_angular_vel * abs(new_angular_vel))
    costs[3] = cost
    
    # Select action with minimum cost
    best_action = costs.index(min(costs))
    
    # Avoid oscillations by preventing action changes if we're already in a safe state
    if (abs(vy) < 0.04 and abs(angle) < 0.008 and abs(angular_vel) < 0.008 and abs(x) < 0.015):
        # If we're in a relatively stable state, continue with current action or do nothing
        if last_action != 0:
            return last_action
        else:
            return 0
    
    return best_action

