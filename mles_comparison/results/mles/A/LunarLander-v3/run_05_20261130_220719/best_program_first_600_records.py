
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

    # Already landed
    if leg1_contact == 1 and leg2_contact == 1:
        return 0

    # Define target landing point
    target_x, target_y = 0.0, 0.0

    # Define thresholds for safe landing
    SAFE_VY = 0.25
    SAFE_ANGLE = 0.15
    SAFE_ANGULAR_VEL = 0.2
    LAND_HEIGHT = 0.2
    LAND_VY_THRESHOLD = 0.15
    LAND_ANGLE_THRESHOLD = 0.05
    LAND_ANGULAR_VEL_THRESHOLD = 0.05

    # Physics constants
    g = 1.0  # gravitational acceleration
    dt = 0.1  # time step for prediction

    def predict_state(action, state, steps=5):
        """Predict state for 'steps' steps under given action."""
        x, y, vx, vy, angle, angular_vel, _, _ = state
        states = [state]

        for _ in range(steps):
            # Apply action effects
            if action == 1:  # left engine
                angular_acc = 0.15
            elif action == 3:  # right engine
                angular_acc = -0.15
            else:
                angular_acc = 0

            if action == 2:  # main engine
                vy_acc = -0.6
            else:
                vy_acc = 0

            # Update physics
            new_angle = angle + angular_vel * dt
            new_angular_vel = angular_vel + angular_acc * dt
            new_vy = vy + (vy_acc - g) * dt
            new_vx = vx
            new_y = y + vy * dt
            new_x = x + vx * dt

            # Update state
            x, y, vx, vy, angle, angular_vel = new_x, new_y, new_vx, new_vy, new_angle, new_angular_vel
            states.append([x, y, vx, vy, angle, angular_vel, 0, 0])  # legs not yet in contact

        return states

    def compute_cost(action, state):
        """Compute a cost for taking 'action' from current 'state'."""
        predicted_states = predict_state(action, state, steps=3)
        total_cost = 0.0

        for i, ps in enumerate(predicted_states):
            x, y, vx, vy, angle, angular_vel, _, _ = ps

            # Cost for distance from target
            dist_cost = np.sqrt((x - target_x)**2 + (y - target_y)**2)

            # Cost for vertical speed
            vy_cost = abs(vy) / SAFE_VY

            # Cost for angle and angular velocity
            angle_cost = abs(angle) / SAFE_ANGLE
            angular_vel_cost = abs(angular_vel) / SAFE_ANGULAR_VEL

            # Cost for stability
            stability_cost = angle_cost + angular_vel_cost

            # Combine costs
            cost = dist_cost + vy_cost + stability_cost
            total_cost += cost * (1.0 + i * 0.1)  # weight future steps more

        return total_cost

    # Evaluate all possible actions
    actions = [0, 1, 2, 3]
    costs = [compute_cost(a, s) for a in actions]

    # Find the action with minimum cost
    best_action = actions[np.argmin(costs)]

    # Special overrides for critical conditions
    if y < LAND_HEIGHT and abs(vy) < LAND_VY_THRESHOLD and abs(angle) < LAND_ANGLE_THRESHOLD and abs(angular_vel) < LAND_ANGULAR_VEL_THRESHOLD:
        return 2  # Fire main engine for soft landing

    if abs(vy) > 0.5 and y < 1.0:
        return 2  # Emergency braking

    if abs(angle) > 0.12:
        return 3 if angle > 0 else 1  # Correct tilt

    if abs(angular_vel) > 0.15:
        return 1 if angular_vel > 0 else 3  # Correct rotation

    if abs(x) > 0.1:
        return 1 if x > 0 else 3  # Horizontal correction

    # Return the action with lowest cost
    return best_action

