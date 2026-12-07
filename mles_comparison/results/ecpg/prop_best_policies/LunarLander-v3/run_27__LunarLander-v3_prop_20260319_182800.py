import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.target_x = 0.0
        self.target_y = 0.0
        self.target_vx = 0.0
        self.target_vy = 0.0
        self.target_angle = 0.0
        self.max_altitude = 1.0
        self.min_altitude = 0.0
        self.max_velocity = 1.0
        self.min_velocity = 0.0
        self.max_angle = 0.5
        self.min_angle = -0.5
        self.land_threshold = 0.05
        self.landing_speed_threshold = 0.10
        self.stable_angle_threshold = 0.04
        self.stable_velocity_threshold = 0.04
        self.max_thrust_duration = 2
        self.thrust_timer = 0
        self.last_action = 0
        self.landing_detected = False
        self.angle_kp = 3.5
        self.angle_kd = 1.8
        self.velocity_kp = 2.8
        self.velocity_kd = 1.2
        self.landing_zone_width = 0.30
        self.min_landing_altitude = 0.10
        self.max_landing_speed = 0.12
        self.max_landing_angle = 0.06
        self.thrust_reduction_factor = 0.6
        self.landing_zone_center = 0.0
        self.landing_zone_tolerance = 0.02
        self.vertical_approach_threshold = 0.25
        self.horizontal_correction_threshold = 0.08
        self.stabilization_threshold = 0.04
        self.max_side_thrust_duration = 2
        self.side_thrust_timer = 0
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.prev_vx = 0.0
        self.prev_vy = 0.0
        self.prev_angle = 0.0
        self.prev_angular_velocity = 0.0
        self.prev_leg0_contact = 0
        self.prev_leg1_contact = 0
        self.stable_counter = 0
        self.max_stable_counter = 10
        self.landing_zone_detected = False
        self.pid_integral_x = 0.0
        self.pid_integral_y = 0.0
        self.pid_integral_angle = 0.0
        self.pid_derivative_x = 0.0
        self.pid_derivative_y = 0.0
        self.pid_derivative_angle = 0.0
        self.prev_x_error = 0.0
        self.prev_y_error = 0.0
        self.prev_angle_error = 0.0
        self.kp_x = 2.2
        self.ki_x = 0.20
        self.kd_x = 0.8
        self.kp_y = 2.8
        self.ki_y = 0.30
        self.kd_y = 1.5
        self.kp_angle = 3.2
        self.ki_angle = 0.20
        self.kd_angle = 2.0
        self.max_pid_output = 1.0
        self.min_pid_output = -1.0
        self.landing_sequence_started = False
        self.landing_altitude_threshold = 0.5
        self.max_landing_speed_threshold = 0.15
        self.stabilize_angle_threshold = 0.05

    def __call__(self, state):
        x, y, vx, vy, angle, angular_velocity, leg0_contact, leg1_contact = state

        # Reset landing detection if we're not near the ground
        if y > 0.1:
            self.landing_detected = False
            self.landing_zone_detected = False

        # Determine if we're close to landing
        close_to_landing = y < self.land_threshold
        near_landing_zone = abs(x) < self.landing_zone_width and y < self.min_landing_altitude

        # Early detection of landing zone
        if not self.landing_zone_detected and near_landing_zone:
            self.landing_zone_detected = True

        # PID controller for horizontal position
        x_error = self.target_x - x
        self.pid_integral_x += x_error
        self.pid_derivative_x = x_error - self.prev_x_error
        pid_output_x = self.kp_x * x_error + self.ki_x * self.pid_integral_x + self.kd_x * self.pid_derivative_x
        pid_output_x = np.clip(pid_output_x, self.min_pid_output, self.max_pid_output)
        self.prev_x_error = x_error

        # PID controller for vertical position
        y_error = self.target_y - y
        self.pid_integral_y += y_error
        self.pid_derivative_y = y_error - self.prev_y_error
        pid_output_y = self.kp_y * y_error + self.ki_y * self.pid_integral_y + self.kd_y * self.pid_derivative_y
        pid_output_y = np.clip(pid_output_y, self.min_pid_output, self.max_pid_output)
        self.prev_y_error = y_error

        # PID controller for angle
        angle_error = self.target_angle - angle
        self.pid_integral_angle += angle_error
        self.pid_derivative_angle = angle_error - self.prev_angle_error
        pid_output_angle = self.kp_angle * angle_error + self.ki_angle * self.pid_integral_angle + self.kd_angle * self.pid_derivative_angle
        pid_output_angle = np.clip(pid_output_angle, self.min_pid_output, self.max_pid_output)
        self.prev_angle_error = angle_error

        # Determine main thrust based on vertical velocity and PID output
        main_thrust = 0
        if not self.landing_detected:
            # Apply PID for vertical control
            if abs(vy) > 0.5 and y > 0.3:
                main_thrust = 1
            elif abs(vy) > 0.35 and y < 0.3:
                main_thrust = 1
            elif close_to_landing and abs(vy) > self.landing_speed_threshold:
                main_thrust = 1
            elif close_to_landing and abs(vy) <= self.landing_speed_threshold and abs(angle) < self.stable_angle_threshold:
                self.landing_detected = True
                main_thrust = 0
            elif abs(vy) < 0.15 and y < 0.2 and abs(angle) < 0.1:
                main_thrust = 0
            elif y < self.landing_altitude_threshold and abs(vy) > self.max_landing_speed_threshold:
                main_thrust = 1
            elif y < self.landing_altitude_threshold and abs(vy) <= self.max_landing_speed_threshold and abs(angle) < self.stabilize_angle_threshold:
                self.landing_detected = True
                main_thrust = 0

        # Determine side thruster usage for angle stabilization and horizontal correction
        side_thrust = 0
        # Stabilize angle
        if abs(angle) > self.stable_angle_threshold:
            if angle > 0:
                side_thrust = 3  # Fire right engine to counteract left tilt
            else:
                side_thrust = 2  # Fire left engine to counteract right tilt
        # Horizontal correction using PID
        elif abs(x) > self.horizontal_correction_threshold and abs(vx) > 0.05:
            if pid_output_x > 0.1:
                side_thrust = 3
            elif pid_output_x < -0.1:
                side_thrust = 2
        # Fine-tune position near landing
        elif near_landing_zone and abs(x) > self.landing_zone_tolerance:
            if x > 0:
                side_thrust = 3
            else:
                side_thrust = 2

        # If we're near the ground and stable, cut all thrust
        if close_to_landing and abs(vy) <= self.landing_speed_threshold and abs(angle) < self.stable_angle_threshold:
            main_thrust = 0
            side_thrust = 0

        # Apply thrust only if we're not already applying it
        if self.thrust_timer > 0:
            self.thrust_timer -= 1
        else:
            if main_thrust == 1:
                self.thrust_timer = self.max_thrust_duration
            elif side_thrust == 2 or side_thrust == 3:
                self.thrust_timer = self.max_side_thrust_duration

        # Prevent excessive thrusting
        if self.thrust_timer <= 0:
            main_thrust = 0
            side_thrust = 0

        # Choose action based on conditions
        if main_thrust == 1:
            action = 2
        elif side_thrust == 2:
            action = 1
        elif side_thrust == 3:
            action = 3
        else:
            action = 0

        # If we're in the landing zone and stable, stop all thrusting
        if self.landing_detected and abs(vy) <= self.landing_speed_threshold and abs(angle) < self.stable_angle_threshold:
            action = 0

        self.last_action = action
        return int(action)