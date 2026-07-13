import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.prev_action = np.zeros(6)
        self.integral = np.zeros(6)
        self.kp = np.array([12.0, 10.0, 8.0, 12.0, 10.0, 8.0])
        self.ki = np.array([1.5, 1.2, 1.0, 1.5, 1.2, 1.0])
        self.kd = np.array([1.2, 1.0, 0.8, 1.2, 1.0, 0.8])
        self.dt = 0.05
        self.prev_velocity = 0.0
        self.stability_threshold = 0.25
        self.adaptive_gain = 1.0
        self.velocity_threshold = 4.0
        self.forward_reward_weight = 1.0
        self.ctrl_cost_weight = 0.1
        self.prev_rootx = 0.0
        self.prev_reward = 0.0
        self.integral_clamp = 1.2
        self.damping_factor = 0.3
        self.max_torque = 1.0
        self.min_torque = -1.0
        self.ground_contact_threshold = 0.12
        self.stance_duration = np.zeros(6)
        self.stance_start = np.zeros(6)
        self.leg_timing = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.prev_angles = np.zeros(6)
        self.prev_velocities = np.zeros(6)
        self.feedback_gain = 0.5
        self.smoothing_factor = 0.4
        self.balance_threshold = 0.25
        self.stance_phase = np.zeros(6)
        self.phase_counter = 0
        self.gait_pattern = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.torque_limit = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        self.stance_detection_threshold = -0.15
        self.velocity_smoothing = 0.2
        self.stance_threshold = -0.15
        self.max_leg_extension = 1.05
        self.min_leg_extension = -1.05
        self.stance_duration_threshold = 0.12
        self.gait_sync = 0.25
        self.leg_damping = 0.15
        self.feedback_smoothing = 0.25
        self.stability_factor = 0.35
        self.forward_boost = 0.3
        self.stance_boost = 0.2
        self.leg_limit = 0.75
        self.velocity_boost = 0.15
        self.stance_penalty = 0.2
        self.balance_factor = 0.2
        self.velocity_threshold_2 = 3.0
        self.velocity_threshold_3 = 6.0
        self.torque_smoother = 0.2
    
    def __call__(self, state):
        # Extract relevant state components
        rootx = state[0]
        rooty = state[1]
        bthigh = state[2]
        bshin = state[3]
        bfoot = state[4]
        fthigh = state[5]
        fshin = state[6]
        ffoot = state[7]
        rootx_vel = state[8]
        rootz_vel = state[9]
        rooty_vel = state[10]
        bthigh_vel = state[11]
        bshin_vel = state[12]
        bfoot_vel = state[13]
        fthigh_vel = state[14]
        fshin_vel = state[15]
        ffoot_vel = state[16]
        
        # Compute forward velocity with smoothing
        forward_velocity = rootx_vel
        forward_velocity = self.velocity_smoothing * forward_velocity + (1 - self.velocity_smoothing) * self.prev_velocity
        self.prev_velocity = forward_velocity
        
        # Stance phase detection
        front_stance = fthigh < self.stance_detection_threshold
        back_stance = bthigh < self.stance_detection_threshold
        
        # Target angles based on desired motion
        target_angles = np.array([
            0.0 if back_stance else -1.0,  # bthigh
            0.0 if back_stance else -1.0,  # bshin
            0.0 if back_stance else -1.0,  # bfoot
            0.0 if front_stance else -1.0,  # fthigh
            0.0 if front_stance else -1.0,  # fshin
            0.0 if front_stance else -1.0   # ffoot
        ])
        
        # Current angles
        current_angles = np.array([bthigh, bshin, bfoot, fthigh, fshin, ffoot])
        
        # Compute errors
        errors = target_angles - current_angles
        
        # PID control
        action = self.kp * errors
        
        # Add integral term
        self.integral += errors * self.dt
        # Clamp integral term to prevent windup
        self.integral = np.clip(self.integral, -self.integral_clamp, self.integral_clamp)
        action += self.ki * self.integral
        
        # Add derivative term
        derivative = (errors - self.prev_action) / self.dt
        action += self.kd * derivative
        
        # Update previous action
        self.prev_action = errors
        
        # Stability correction with adaptive gain
        if rootx_vel < -self.stability_threshold:
            action[3] += 0.7 * self.adaptive_gain  # Increase front thigh torque
            action[4] += 0.7 * self.adaptive_gain  # Increase front shin torque
            action[5] += 0.7 * self.adaptive_gain  # Increase front foot torque
            
        # Adaptive gain adjustment based on velocity
        if forward_velocity > self.velocity_threshold:
            self.adaptive_gain = 0.35
        elif forward_velocity > 2.5:
            self.adaptive_gain = 0.55
        else:
            self.adaptive_gain = 1.0
            
        # Ensure stability by limiting excessive torque
        action = np.clip(action, self.min_torque, self.max_torque)
        
        # Apply damping to reduce oscillations
        action[0] -= self.damping_factor * bthigh_vel  # Back thigh damping
        action[1] -= self.damping_factor * bshin_vel   # Back shin damping
        action[2] -= self.damping_factor * bfoot_vel   # Back foot damping
        action[3] -= self.damping_factor * fthigh_vel  # Front thigh damping
        action[4] -= self.damping_factor * fshin_vel   # Front shin damping
        action[5] -= self.damping_factor * ffoot_vel   # Front foot damping
        
        # Penalty for backward motion
        if rootx_vel < 0:
            action[0] += 0.2  # Encourage forward motion with back thigh
            action[1] += 0.2  # Encourage forward motion with back shin
            action[2] += 0.2  # Encourage forward motion with back foot
            
        # Reduce vertical oscillations by limiting torque on shins and feet
        action[1] = np.clip(action[1], -1.0, 1.0)  # Limit back shin torque
        action[4] = np.clip(action[4], -1.0, 1.0)  # Limit front shin torque
        action[2] = np.clip(action[2], -1.0, 1.0)  # Limit back foot torque
        action[5] = np.clip(action[5], -1.0, 1.0)  # Limit front foot torque
        
        # Increase forward torque on front thighs
        action[3] = np.clip(action[3], -1.0, 1.0)
        action[3] += 0.3  # Encourage forward motion with front thigh
        
        # Add phase synchronization to prevent backward drift
        if forward_velocity > 2.0:
            # Synchronize leg timing to maintain forward momentum
            action[0] -= 0.06  # Reduce back thigh retraction
            action[1] -= 0.06  # Reduce back shin retraction
            action[2] -= 0.06  # Reduce back foot retraction
            
        # Ensure feet stay grounded during stance phase
        if front_stance:
            action[4] = np.clip(action[4], -0.7, 0.7)  # Limit front shin torque during stance
            action[5] = np.clip(action[5], -0.7, 0.7)  # Limit front foot torque during stance
            
        if back_stance:
            action[1] = np.clip(action[1], -0.7, 0.7)  # Limit back shin torque during stance
            action[2] = np.clip(action[2], -0.7, 0.7)  # Limit back foot torque during stance
            
        # Boost front leg extension for better forward propulsion
        if not front_stance:
            action[3] += 0.2  # Encourage front thigh extension
            action[4] += 0.2  # Encourage front shin extension
            action[5] += 0.2  # Encourage front foot extension
            
        # Prevent excessive retraction that causes backward drift
        if rootx_vel < 0.4 and not front_stance:
            action[3] -= 0.2  # Reduce front thigh retraction
            action[4] -= 0.2  # Reduce front shin retraction
            action[5] -= 0.2  # Reduce front foot retraction
            
        # Add feedback control for lateral stability
        lateral_error = rooty_vel
        action[0] -= self.feedback_gain * lateral_error  # Back thigh
        action[1] -= self.feedback_gain * lateral_error  # Back shin
        action[2] -= self.feedback_gain * lateral_error  # Back foot
        action[3] -= self.feedback_gain * lateral_error  # Front thigh
        action[4] -= self.feedback_gain * lateral_error  # Front shin
        action[5] -= self.feedback_gain * lateral_error  # Front foot
        
        # Smooth action transitions
        action = self.smoothing_factor * action + (1 - self.smoothing_factor) * self.prev_action
        
        # Balance front and back leg torques
        if abs(rooty_vel) > self.balance_threshold:
            # Reduce lateral torque on front legs
            action[3] *= 0.45
            action[4] *= 0.45
            action[5] *= 0.45
            
        # Prevent over-extension of back thigh
        if bthigh > 0.6:
            action[0] *= 0.55
            
        # Ensure consistent gait pattern
        if self.phase_counter % 7 == 0:
            self.gait_pattern = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.phase_counter += 1
        
        # Additional stability improvements
        # Limit leg extension to prevent crossing
        if bthigh > self.max_leg_extension:
            action[0] *= 0.75
        if fthigh > self.max_leg_extension:
            action[3] *= 0.75
            
        # Reduce leg swing amplitude to prevent instability
        if bshin < self.min_leg_extension:
            action[1] = np.clip(action[1], -1.0, 0.45)
        if fshin < self.min_leg_extension:
            action[4] = np.clip(action[4], -1.0, 0.45)
            
        # Apply additional damping for stability
        action[0] -= self.leg_damping * bthigh_vel
        action[1] -= self.leg_damping * bshin_vel
        action[2] -= self.leg_damping * bfoot_vel
        action[3] -= self.leg_damping * fthigh_vel
        action[4] -= self.leg_damping * fshin_vel
        action[5] -= self.leg_damping * ffoot_vel
        
        # Boost forward momentum at higher velocities
        if forward_velocity > self.velocity_threshold_2:
            action[3] += self.velocity_boost
            action[4] += self.velocity_boost
            action[5] += self.velocity_boost
            
        # Further boost at very high velocities
        if forward_velocity > self.velocity_threshold_3:
            action[0] += self.stance_boost
            action[1] += self.stance_boost
            action[2] += self.stance_boost
            
        # Ensure consistent leg timing
        if front_stance and not back_stance:
            action[0] -= self.gait_sync * 0.9
            action[1] -= self.gait_sync * 0.9
            action[2] -= self.gait_sync * 0.9
            
        if back_stance and not front_stance:
            action[3] -= self.gait_sync * 0.9
            action[4] -= self.gait_sync * 0.9
            action[5] -= self.gait_sync * 0.9
            
        # Reduce torque on stance legs to prevent backward kicks
        if front_stance:
            action[3] = max(action[3], 0.0)
            action[4] = max(action[4], 0.0)
            action[5] = max(action[5], 0.0)
        if back_stance:
            action[0] = max(action[0], 0.0)
            action[1] = max(action[1], 0.0)
            action[2] = max(action[2], 0.0)
            
        # Apply torque smoothing
        action = self.torque_smoother * action + (1 - self.torque_smoother) * self.prev_action
        
        # Final torque clamping
        action = np.clip(action, self.min_torque, self.max_torque)
        
        return action