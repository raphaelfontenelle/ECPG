"""
Gymnasium Environment Information - Pre-loaded Database
No internet connection required - all environment info is embedded
"""

import gymnasium as gym
from typing import Dict, List


class EnvironmentScraper:
    def __init__(self):
        """Initialize with pre-loaded environment database"""
        self.env_database = self._build_environment_database()
    
    def _build_environment_database(self) -> Dict[str, Dict]:
        """
        Pre-loaded database with detailed information about Gymnasium environments
        
        Returns:
            Dictionary mapping environment names to their specifications
        """
        return {
            # ========== CLASSIC CONTROL ==========
            'CartPole-v1': {
                'name': 'CartPole-v1',
                'category': 'Classic Control',
                'action_type': 'discrete',
                'action_dims': 2,
                'obs_type': 'continuous',
                'obs_dims': 4,
                'description': 'Balance a pole on a cart by moving left or right. The cart can move along a frictionless track. The goal is to prevent the pole from falling over.',
                'observation_info': 'Cart Position, Cart Velocity, Pole Angle, Pole Angular Velocity',
                'action_info': '0: Push cart to the left, 1: Push cart to the right',
                'difficulty': 'Easy'
            },
            
            'MountainCar-v0': {
                'name': 'MountainCar-v0',
                'category': 'Classic Control',
                'action_type': 'discrete',
                'action_dims': 3,
                'obs_type': 'continuous',
                'obs_dims': 2,
                'description': 'Drive an underpowered car up a steep mountain by building momentum through back-and-forth movement.',
                'observation_info': 'Car Position, Car Velocity',
                'action_info': '0: Accelerate to the left, 1: Don\'t accelerate, 2: Accelerate to the right',
                'difficulty': 'Medium'
            },
            
            'MountainCarContinuous-v0': {
                'name': 'MountainCarContinuous-v0',
                'category': 'Classic Control',
                'action_type': 'continuous',
                'action_dims': 1,
                'obs_type': 'continuous',
                'obs_dims': 2,
                'description': 'Continuous control version of MountainCar. Apply continuous force to drive the car up the mountain.',
                'observation_info': 'Car Position, Car Velocity',
                'action_info': 'Force applied to the car (continuous value between -1 and 1)',
                'difficulty': 'Medium'
            },
            
            'Acrobot-v1': {
                'name': 'Acrobot-v1',
                'category': 'Classic Control',
                'action_type': 'discrete',
                'action_dims': 3,
                'obs_type': 'continuous',
                'obs_dims': 6,
                'description': 'Swing up a two-link robotic arm to reach a target height by applying torque to the joint.',
                'observation_info': 'Cosine/Sine of link angles, Angular velocities',
                'action_info': '0: Apply -1 torque, 1: Apply 0 torque, 2: Apply +1 torque',
                'difficulty': 'Medium'
            },
            
            'Pendulum-v1': {
                'name': 'Pendulum-v1',
                'category': 'Classic Control',
                'action_type': 'continuous',
                'action_dims': 1,
                'obs_type': 'continuous',
                'obs_dims': 3,
                'description': """The inverted pendulum swingup problem is based on the classic problem in control theory.
The system consists of a pendulum attached at one end to a fixed point, and the other end being free.
The pendulum starts in a random position and the goal is to apply torque on the free end to swing it
into an upright position, with its center of gravity right above the fixed point.
The episode truncates at 200 time steps.""",
                'observation_info': 'x = cos(theta), y = sin(theta), Angular velocity (theta_dot)',
                'action_info': 'Torque applied to the pendulum (continuous value between -2 and 2)',
                'difficulty': 'Easy',
                
                # DETAILED ACTION SPACE TABLE
                'action_space_detail': {
                    'type': 'Box(-2.0, 2.0, (1,), float32)',
                    'actions': [
                        {'num': 0, 'action': 'Torque applied to free end of pendulum', 'min': -2.0, 'max': 2.0, 'name': 'torque', 'joint': 'hinge', 'unit': 'torque (N m)'}
                    ]
                },
                
                # DETAILED OBSERVATION SPACE TABLE
                'observation_space_detail': {
                    'type': 'Box([-1. -1. -8.], [1. 1. 8.], (3,), float32)',
                    'observations': [
                        {'num': 0, 'observation': 'x = cos(theta) - horizontal position of pendulum end', 'min': -1.0, 'max': 1.0, 'name': 'cos_theta', 'joint': 'NA', 'unit': 'unitless'},
                        {'num': 1, 'observation': 'y = sin(theta) - vertical position of pendulum end', 'min': -1.0, 'max': 1.0, 'name': 'sin_theta', 'joint': 'NA', 'unit': 'unitless'},
                        {'num': 2, 'observation': 'Angular velocity of pendulum', 'min': -8.0, 'max': 8.0, 'name': 'theta_dot', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'}
                    ],
                    'note': 'theta=0 means pendulum is pointing UP (upright position is the goal)'
                },
                
                # REWARD FUNCTION - CRITICAL FOR LLM TO UNDERSTAND
                'reward_function': {
                    'formula': 'reward = -(theta^2 + 0.1 * theta_dot^2 + 0.001 * torque^2)',
                    'theta_cost': 'theta^2 where theta is normalized to [-pi, pi], with 0 being upright. Penalizes deviation from upright.',
                    'velocity_cost': '0.1 * theta_dot^2 penalizes high angular velocity',
                    'torque_cost': '0.001 * torque^2 penalizes large control inputs',
                    'min_reward': '-(pi^2 + 0.1 * 8^2 + 0.001 * 2^2) = -16.2736 (worst case: upside down, max velocity, max torque)',
                    'max_reward': '0 (best case: upright, zero velocity, zero torque)',
                    'goal': 'Swing pendulum to upright position (theta=0, cos=1, sin=0) and keep it there with minimal velocity and torque'
                },
                
                # EPISODE CONFIGURATION
                'episode_config': {
                    'termination': 'Never terminates early',
                    'truncation': '200 timesteps',
                    'starting_state': 'Random angle in [-pi, pi], random angular velocity in [-1, 1]',
                    'solved_threshold': -200.0  # Approximate threshold for good performance
                }
            },
            
            # ========== BOX2D ==========
            'LunarLander-v3': {
                'name': 'LunarLander-v3',
                'category': 'Box2D',
                'action_type': 'discrete',
                'action_dims': 4,
                'obs_type': 'continuous',
                'obs_dims': 8,
                'description': 'Land a spacecraft safely on the moon between two flags. Control main engine and side thrusters.',
                'observation_info': 'Position (x, y), Velocity (x, y), Angle, Angular velocity, Leg contact (left, right)',
                'action_info': '0: Do nothing, 1: Fire left engine, 2: Fire main engine, 3: Fire right engine',
                'difficulty': 'Medium',
                
                # REWARD FUNCTION
                'reward_function': {
                    'formula': 'reward = shaping_reward + landing_bonus - crash_penalty - fuel_cost',
                    'shaping_reward': 'Continuous reward based on: distance to landing pad, velocity (slower is better), angle (upright is better), leg contact',
                    'landing_bonus': '+100 points for each leg that contacts the ground safely',
                    'crash_penalty': '-100 points if the lander crashes (too fast or wrong angle)',
                    'fuel_cost': '-0.3 points for firing main engine, -0.03 for side engines per frame',
                    'goal': 'Land softly between the two flags (x=0) with minimal fuel. Ideal: upright, slow descent, both legs touching.'
                }
            },
            
            'LunarLanderContinuous-v3': {
                'name': 'LunarLanderContinuous-v3',
                'category': 'Box2D',
                'action_type': 'continuous',
                'action_dims': 2,
                'obs_type': 'continuous',
                'obs_dims': 8,
                'description': 'Continuous control version of LunarLander. Control engines with continuous values.',
                'observation_info': 'Position (x, y), Velocity (x, y), Angle, Angular velocity, Leg contact (left, right)',
                'action_info': 'Main engine power (-1 to 1), Side engine power (-1 to 1)',
                'difficulty': 'Hard',
                
                # REWARD FUNCTION
                'reward_function': {
                    'formula': 'reward = shaping_reward + landing_bonus - crash_penalty - fuel_cost',
                    'shaping_reward': 'Continuous reward based on: distance to landing pad, velocity (slower is better), angle (upright is better), leg contact',
                    'landing_bonus': '+100 points for each leg that contacts the ground safely',
                    'crash_penalty': '-100 points if the lander crashes (too fast or wrong angle)',
                    'fuel_cost': 'Proportional to engine power: -0.3 x |main_engine| - 0.03 x |side_engine| per frame',
                    'goal': 'Land softly between the two flags (x=0) with minimal fuel. Ideal: upright, slow descent, both legs touching.'
                }
            },
            
            'BipedalWalker-v3': {
                'name': 'BipedalWalker-v3',
                'category': 'Box2D',
                'action_type': 'continuous',
                'action_dims': 4,
                'obs_type': 'continuous',
                'obs_dims': 24,
                'description': 'Teach a 2D bipedal robot to walk forward. Control torques applied to 4 joints.',
                'observation_info': 'Hull angle/velocity, Joint angles/velocities, Leg ground contact, LIDAR sensors',
                'action_info': 'Torques for: Hip joint 1, Knee joint 1, Hip joint 2, Knee joint 2',
                'difficulty': 'Hard',
                
                # REWARD FUNCTION
                'reward_function': {
                    'formula': 'reward = forward_progress - motor_cost - fall_penalty',
                    'forward_progress': '+130 points total for walking to the end of the terrain (300 units forward)',
                    'motor_cost': 'Small penalty proportional to motor torque used (encourages efficiency)',
                    'fall_penalty': '-100 points if the robot falls (hull touches ground)',
                    'goal': 'Walk forward as far as possible without falling. Efficient gait is rewarded. Total reward of +300 is considered solved.'
                }
            },
            
            'BipedalWalkerHardcore-v3': {
                'name': 'BipedalWalkerHardcore-v3',
                'category': 'Box2D',
                'action_type': 'continuous',
                'action_dims': 4,
                'obs_type': 'continuous',
                'obs_dims': 24,
                'description': 'Hardcore version of BipedalWalker with obstacles like stairs, pits, and hurdles.',
                'observation_info': 'Hull angle/velocity, Joint angles/velocities, Leg ground contact, LIDAR sensors',
                'action_info': 'Torques for: Hip joint 1, Knee joint 1, Hip joint 2, Knee joint 2',
                'difficulty': 'Very Hard',
                
                # REWARD FUNCTION
                'reward_function': {
                    'formula': 'reward = forward_progress - motor_cost - fall_penalty',
                    'forward_progress': '+130 points total for walking to the end of the terrain with obstacles',
                    'motor_cost': 'Small penalty proportional to motor torque used',
                    'fall_penalty': '-100 points if the robot falls or hits an obstacle',
                    'goal': 'Navigate terrain with stairs, pits, and hurdles without falling. Total reward of +300 is considered solved.'
                }
            },
            
            'CarRacing-v2': {
                'name': 'CarRacing-v2',
                'category': 'Box2D',
                'action_type': 'continuous',
                'action_dims': 3,
                'obs_type': 'continuous',
                'obs_dims': 96*96*3,
                'description': 'Race a car on a randomly generated track. The observation is a top-down RGB image.',
                'observation_info': '96x96 RGB image of track from above',
                'action_info': 'Steering (-1 to 1), Gas (0 to 1), Brake (0 to 1)',
                'difficulty': 'Hard'
            },
            
            # ========== MUJOCO ==========
            'Swimmer-v5': {
                'name': 'Swimmer-v5',
                'category': 'MuJoCo',
                'action_type': 'continuous',
                'action_dims': 2,
                'obs_type': 'continuous',
                'obs_dims': 8,
                'description': '''Swimmer is a 2D robot consisting of three or more segments (links) connected by articulation joints (rotors) forming a linear chain. 
The swimmer is suspended in a two-dimensional pool and the goal is to move as fast as possible towards the right by applying torque to the rotors and using fluid friction.
Default configuration: n=3 body parts, length li=0.1, viscous-friction coefficient k=0.1.
Based on: Remi Coulom's PhD thesis "Reinforcement Learning Using Neural Networks, with Applications to Motor Control".''',
                'observation_info': '''Angle of front tip, angles of 2 rotors, velocity of tip (x,y), angular velocity of front tip, angular velocities of 2 rotors.
Total: 8 observations (x-y coordinates excluded by default).''',
                'action_info': 'Torques for 2 rotors: First rotor (between front and middle segment), Second rotor (between middle and back segment)',
                'difficulty': 'Easy',
                
                # DETAILED ACTION SPACE TABLE
                'action_space_detail': {
                    'type': 'Box(-1, 1, (2,), float32)',
                    'actions': [
                        {'num': 0, 'action': 'Torque applied on the first rotor', 'min': -1, 'max': 1, 'name': 'motor1_rot', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 1, 'action': 'Torque applied on the second rotor', 'min': -1, 'max': 1, 'name': 'motor2_rot', 'joint': 'hinge', 'unit': 'torque (N m)'}
                    ]
                },
                
                # DETAILED OBSERVATION SPACE TABLE
                'observation_space_detail': {
                    'type': 'Box(-Inf, Inf, (8,), float64)',
                    'observations': [
                        {'num': 0, 'observation': 'angle of the front tip', 'min': '-Inf', 'max': 'Inf', 'name': 'free_body_rot', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 1, 'observation': 'angle of the first rotor', 'min': '-Inf', 'max': 'Inf', 'name': 'motor1_rot', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 2, 'observation': 'angle of the second rotor', 'min': '-Inf', 'max': 'Inf', 'name': 'motor2_rot', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 3, 'observation': 'velocity of the tip along the x-axis', 'min': '-Inf', 'max': 'Inf', 'name': 'slider1', 'joint': 'slide', 'unit': 'velocity (m/s)'},
                        {'num': 4, 'observation': 'velocity of the tip along the y-axis', 'min': '-Inf', 'max': 'Inf', 'name': 'slider2', 'joint': 'slide', 'unit': 'velocity (m/s)'},
                        {'num': 5, 'observation': 'angular velocity of front tip', 'min': '-Inf', 'max': 'Inf', 'name': 'free_body_rot', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 6, 'observation': 'angular velocity of first rotor', 'min': '-Inf', 'max': 'Inf', 'name': 'motor1_rot', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 7, 'observation': 'angular velocity of second rotor', 'min': '-Inf', 'max': 'Inf', 'name': 'motor2_rot', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'}
                    ],
                    'excluded': 'x-coordinate and y-coordinate of front tip (excluded by default but available in info)'
                },
                
                # REWARD FUNCTION
                'reward_function': {
                    'formula': 'reward = forward_reward - ctrl_cost',
                    'forward_reward': 'w_forward x (dx/dt), where dx = x_after - x_before, dt = frame_skip x frametime (default: 4 x 0.01 = 0.04), w_forward = 1.0 (default)',
                    'ctrl_cost': 'w_control x ||action||^2_2, where w_control = 1e-4 (default)',
                    'goal': 'Maximize forward velocity (move right) while minimizing control effort'
                },
                
                # EPISODE CONFIGURATION
                'episode_config': {
                    'termination': 'Never terminates',
                    'truncation': '1000 timesteps (default)',
                    'starting_state': 'Uniform random perturbations around zero with reset_noise_scale',
                    'solved_threshold': None  # No official threshold
                }
            },
            
            'Reacher-v5': {
                'name': 'Reacher-v5',
                'category': 'MuJoCo',
                'action_type': 'continuous',
                'action_dims': 2,
                'obs_type': 'continuous',
                'obs_dims': 10,
                'description': '''Reacher is a two-jointed robot arm. The goal is to move the robot's end effector (called fingertip) close to a target that is spawned at a random position.
The reacher is a simple 2-DOF (degrees of freedom) planar manipulator consisting of two links connected by hinge joints. The fingertip must reach a randomly placed target.
Based on: Classic control problem for robotic manipulation and reaching tasks.''',
                'observation_info': '''Cosines and sines of joint angles (4 elements), target coordinates (2 elements), angular velocities of joints (2 elements), 
vector between fingertip and target (2 elements). Total: 10 observations (transformed joint positions + goal position + velocities + distance).''',
                'action_info': 'Torques for 2 joints: First hinge (connecting link to fixture point), Second hinge (connecting the two links)',
                'difficulty': 'Easy-Medium',
                
                # DETAILED ACTION SPACE TABLE
                'action_space_detail': {
                    'type': 'Box(-1, 1, (2,), float32)',
                    'actions': [
                        {'num': 0, 'action': 'Torque applied at the first hinge (connecting the link to the point of fixture)', 'min': -1, 'max': 1, 'name': 'joint0', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 1, 'action': 'Torque applied at the second hinge (connecting the two links)', 'min': -1, 'max': 1, 'name': 'joint1', 'joint': 'hinge', 'unit': 'torque (N m)'}
                    ]
                },
                
                # DETAILED OBSERVATION SPACE TABLE
                'observation_space_detail': {
                    'type': 'Box(-Inf, Inf, (10,), float64)',
                    'observations': [
                        {'num': 0, 'observation': 'cosine of the angle of the first arm', 'min': '-Inf', 'max': 'Inf', 'name': 'cos(joint0)', 'joint': 'hinge', 'unit': 'unitless'},
                        {'num': 1, 'observation': 'cosine of the angle of the second arm', 'min': '-Inf', 'max': 'Inf', 'name': 'cos(joint1)', 'joint': 'hinge', 'unit': 'unitless'},
                        {'num': 2, 'observation': 'sine of the angle of the first arm', 'min': '-Inf', 'max': 'Inf', 'name': 'sin(joint0)', 'joint': 'hinge', 'unit': 'unitless'},
                        {'num': 3, 'observation': 'sine of the angle of the second arm', 'min': '-Inf', 'max': 'Inf', 'name': 'sin(joint1)', 'joint': 'hinge', 'unit': 'unitless'},
                        {'num': 4, 'observation': 'x-coordinate of the target', 'min': '-Inf', 'max': 'Inf', 'name': 'target_x', 'joint': 'slide', 'unit': 'position (m)'},
                        {'num': 5, 'observation': 'y-coordinate of the target', 'min': '-Inf', 'max': 'Inf', 'name': 'target_y', 'joint': 'slide', 'unit': 'position (m)'},
                        {'num': 6, 'observation': 'angular velocity of the first arm', 'min': '-Inf', 'max': 'Inf', 'name': 'joint0', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 7, 'observation': 'angular velocity of the second arm', 'min': '-Inf', 'max': 'Inf', 'name': 'joint1', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 8, 'observation': 'x-value of position_fingertip - position_target', 'min': '-Inf', 'max': 'Inf', 'name': 'NA', 'joint': 'slide', 'unit': 'position (m)'},
                        {'num': 9, 'observation': 'y-value of position_fingertip - position_target', 'min': '-Inf', 'max': 'Inf', 'name': 'NA', 'joint': 'slide', 'unit': 'position (m)'}
                    ],
                    'excluded': 'z-value of position_fingertip - position_target (constantly 0 since reacher is 2D)',
                    'note': 'State is created by combining transformed positions (cos/sin) and performing calculations (fingertip - target distance)'
                },
                
                # REWARD FUNCTION
                'reward_function': {
                    'formula': 'reward = reward_distance + reward_control',
                    'reward_distance': 'Negative distance from fingertip to target: -1.0 * euclidean_distance(fingertip, target). More negative when farther from target',
                    'reward_control': 'Control penalty: -0.1 * sum(action^2). Penalizes large actions to encourage smooth movements',
                    'goal': 'Minimize distance to target while minimizing control effort (reach target with smooth movements)'
                },
                
                # EPISODE CONFIGURATION
                'episode_config': {
                    'termination': 'Never terminates',
                    'truncation': '50 timesteps (default) - much shorter than other MuJoCo environments',
                    'starting_state': 'Arm angles: uniform[-0.1, 0.1], Target: random on sphere radius 0.2, Velocities: uniform[-0.005, 0.005]',
                    'solved_threshold': None,  # No official threshold
                    'frame_rate': 'Default frame_skip=2, frametime=0.01, so dt = 2 * 0.01 = 0.02 seconds per step'
                }
            },
            
            # ========== MUJOCO ==========
            'Ant-v5': {
                'name': 'Ant-v5',
                'category': 'MuJoCo',
                'action_type': 'continuous',
                'action_dims': 8,
                'obs_type': 'continuous',
                'obs_dims': 105,
                'description': '''Ant is a 3D quadruped robot consisting of a torso (free rotational body) with four legs attached to it, where each leg has two body parts.
The goal is to coordinate the four legs to move in the forward (right) direction by applying torque to the eight hinges connecting the two body parts of each leg and the torso (nine body parts and eight hinges).
Note: The robot is called "Ant" but is actually 75cm tall and weighs 910.88g, with the torso being 327.25g and each leg being 145.91g.
Based on: Schulman, Moritz, Levine, Jordan, and Abbeel "High-Dimensional Continuous Control Using Generalized Advantage Estimation".''',
                'observation_info': '''Z-coordinate of torso, w/x/y/z-orientation of torso, angles of 8 joints (4 hips, 4 ankles), 
velocities of x/y/z-coordinates of torso, angular velocities of torso, angular velocities of all 8 joints.
Plus 78 contact force elements (cfrc_ext). Total: 105 observations (x-y coordinates excluded by default).''',
                'action_info': 'Torques for 8 joints: Back right hip/ankle, Front left hip/ankle, Front right hip/ankle, Back left hip/ankle',
                'difficulty': 'Hard',
                
                # DETAILED ACTION SPACE TABLE
                'action_space_detail': {
                    'type': 'Box(-1, 1, (8,), float32)',
                    'actions': [
                        {'num': 0, 'action': 'Torque applied on the rotor between the torso and back right hip', 'min': -1, 'max': 1, 'name': 'hip_4 (right_back_leg)', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 1, 'action': 'Torque applied on the rotor between the back right two links', 'min': -1, 'max': 1, 'name': 'angle_4 (right_back_leg)', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 2, 'action': 'Torque applied on the rotor between the torso and front left hip', 'min': -1, 'max': 1, 'name': 'hip_1 (front_left_leg)', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 3, 'action': 'Torque applied on the rotor between the front left two links', 'min': -1, 'max': 1, 'name': 'angle_1 (front_left_leg)', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 4, 'action': 'Torque applied on the rotor between the torso and front right hip', 'min': -1, 'max': 1, 'name': 'hip_2 (front_right_leg)', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 5, 'action': 'Torque applied on the rotor between the front right two links', 'min': -1, 'max': 1, 'name': 'angle_2 (front_right_leg)', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 6, 'action': 'Torque applied on the rotor between the torso and back left hip', 'min': -1, 'max': 1, 'name': 'hip_3 (back_leg)', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 7, 'action': 'Torque applied on the rotor between the back left two links', 'min': -1, 'max': 1, 'name': 'angle_3 (back_leg)', 'joint': 'hinge', 'unit': 'torque (N m)'}
                    ]
                },
                
                # DETAILED OBSERVATION SPACE TABLE (primeiras 27, sem cfrc_ext)
                'observation_space_detail': {
                    'type': 'Box(-Inf, Inf, (105,), float64)',
                    'observations': [
                        {'num': 0, 'observation': 'z-coordinate of the torso (centre)', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'position (m)'},
                        {'num': 1, 'observation': 'w-orientation of the torso (centre)', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'angle (rad)'},
                        {'num': 2, 'observation': 'x-orientation of the torso (centre)', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'angle (rad)'},
                        {'num': 3, 'observation': 'y-orientation of the torso (centre)', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'angle (rad)'},
                        {'num': 4, 'observation': 'z-orientation of the torso (centre)', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'angle (rad)'},
                        {'num': 5, 'observation': 'angle between torso and first link on front left', 'min': '-Inf', 'max': 'Inf', 'name': 'hip_1 (front_left_leg)', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 6, 'observation': 'angle between the two links on the front left', 'min': '-Inf', 'max': 'Inf', 'name': 'ankle_1 (front_left_leg)', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 7, 'observation': 'angle between torso and first link on front right', 'min': '-Inf', 'max': 'Inf', 'name': 'hip_2 (front_right_leg)', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 8, 'observation': 'angle between the two links on the front right', 'min': '-Inf', 'max': 'Inf', 'name': 'ankle_2 (front_right_leg)', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 9, 'observation': 'angle between torso and first link on back left', 'min': '-Inf', 'max': 'Inf', 'name': 'hip_3 (back_leg)', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 10, 'observation': 'angle between the two links on the back left', 'min': '-Inf', 'max': 'Inf', 'name': 'ankle_3 (back_leg)', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 11, 'observation': 'angle between torso and first link on back right', 'min': '-Inf', 'max': 'Inf', 'name': 'hip_4 (right_back_leg)', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 12, 'observation': 'angle between the two links on the back right', 'min': '-Inf', 'max': 'Inf', 'name': 'ankle_4 (right_back_leg)', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 13, 'observation': 'x-coordinate velocity of the torso', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'velocity (m/s)'},
                        {'num': 14, 'observation': 'y-coordinate velocity of the torso', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'velocity (m/s)'},
                        {'num': 15, 'observation': 'z-coordinate velocity of the torso', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'velocity (m/s)'},
                        {'num': 16, 'observation': 'x-coordinate angular velocity of the torso', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'angular velocity (rad/s)'},
                        {'num': 17, 'observation': 'y-coordinate angular velocity of the torso', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'angular velocity (rad/s)'},
                        {'num': 18, 'observation': 'z-coordinate angular velocity of the torso', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'angular velocity (rad/s)'},
                        {'num': 19, 'observation': 'angular velocity of angle between torso and front left link', 'min': '-Inf', 'max': 'Inf', 'name': 'hip_1 (front_left_leg)', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 20, 'observation': 'angular velocity of the angle between front left links', 'min': '-Inf', 'max': 'Inf', 'name': 'ankle_1 (front_left_leg)', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 21, 'observation': 'angular velocity of angle between torso and front right link', 'min': '-Inf', 'max': 'Inf', 'name': 'hip_2 (front_right_leg)', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 22, 'observation': 'angular velocity of the angle between front right links', 'min': '-Inf', 'max': 'Inf', 'name': 'ankle_2 (front_right_leg)', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 23, 'observation': 'angular velocity of angle between torso and back left link', 'min': '-Inf', 'max': 'Inf', 'name': 'hip_3 (back_leg)', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 24, 'observation': 'angular velocity of the angle between back left links', 'min': '-Inf', 'max': 'Inf', 'name': 'ankle_3 (back_leg)', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 25, 'observation': 'angular velocity of angle between torso and back right link', 'min': '-Inf', 'max': 'Inf', 'name': 'hip_4 (right_back_leg)', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 26, 'observation': 'angular velocity of the angle between back right links', 'min': '-Inf', 'max': 'Inf', 'name': 'ankle_4 (right_back_leg)', 'joint': 'hinge', 'unit': 'angle (rad)'}
                        # Plus 78 cfrc_ext elements (external contact forces) - indices 27-104
                    ],
                    'excluded': 'x-coordinate and y-coordinate of torso (excluded by default but available in info)',
                    'note': 'Total 105 observations: 27 position/velocity + 78 contact forces (cfrc_ext)'
                },
                
                # REWARD FUNCTION
                'reward_function': {
                    'formula': 'reward = healthy_reward + forward_reward - ctrl_cost - contact_cost',
                    'healthy_reward': 'Fixed reward of 1.0 for each timestep the Ant is healthy (z-coordinate in [0.2, 1.0])',
                    'forward_reward': 'w_forward x (dx/dt), where dx = x_after - x_before, dt = frame_skip x frametime (default: 5 x 0.01 = 0.05), w_forward = 1.0 (default)',
                    'ctrl_cost': 'w_control x ||action||^2_2, where w_control = 0.5 (default)',
                    'contact_cost': 'w_contact x ||F_contact||^2_2, where w_contact = 5e-4 (default)',
                    'goal': 'Maximize forward movement while staying healthy and minimizing control effort and contact forces'
                },
                
                # EPISODE CONFIGURATION
                'episode_config': {
                    'termination': 'Terminates if unhealthy (z-coordinate not in [0.2, 1.0] or state not finite)',
                    'truncation': '1000 timesteps (default)',
                    'starting_state': 'Random perturbations around initial pose [0, 0, 0.75, 1, 0, ..., 0] with reset_noise_scale',
                    'solved_threshold': None  # No official threshold
                }
            },
            
            'HalfCheetah-v5': {
                'name': 'HalfCheetah-v5',
                'category': 'MuJoCo',
                'action_type': 'continuous',
                'action_dims': 6,
                'obs_type': 'continuous',
                'obs_dims': 17,
                'description': '''HalfCheetah is a 2-dimensional robot consisting of 9 body parts and 8 joints connecting them (including two paws). 
The goal is to apply torque to the joints to make the cheetah run forward (right) as fast as possible, with a positive reward based on distance moved forward and negative reward for moving backward. 
The cheetah's torso and head are fixed, and torque can only be applied to the other 6 joints over the front and back thighs (which connect to the torso), shins (which connect to thighs), and feet (which connect to shins).
Based on: P. Wawrzyski "A Cat-Like Robot Real-Time Learning to Run".''',
                'observation_info': '''Z-coordinate of front tip, Angle of front tip, Angles of back thigh/shin/foot, Angles of front thigh/shin/foot, 
Velocities of x-coordinate of front tip, z-coordinate, angular velocity of front tip, angular velocities of all joints (back thigh/shin/foot, front thigh/shin/foot). 
Total: 17 observations (x-coordinate excluded by default).''',
                'action_info': 'Torques for 6 joints: Back thigh, Back shin, Back foot, Front thigh, Front shin, Front foot',
                'difficulty': 'Medium-Hard',
                
                # DETAILED ACTION SPACE TABLE
                'action_space_detail': {
                    'type': 'Box(-1, 1, (6,), float32)',
                    'actions': [
                        {'num': 0, 'action': 'Torque applied on back thigh rotor', 'min': -1, 'max': 1, 'name': 'bthigh', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 1, 'action': 'Torque applied on back shin rotor', 'min': -1, 'max': 1, 'name': 'bshin', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 2, 'action': 'Torque applied on back foot rotor', 'min': -1, 'max': 1, 'name': 'bfoot', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 3, 'action': 'Torque applied on front thigh rotor', 'min': -1, 'max': 1, 'name': 'fthigh', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 4, 'action': 'Torque applied on front shin rotor', 'min': -1, 'max': 1, 'name': 'fshin', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 5, 'action': 'Torque applied on front foot rotor', 'min': -1, 'max': 1, 'name': 'ffoot', 'joint': 'hinge', 'unit': 'torque (N m)'}
                    ]
                },
                
                # DETAILED OBSERVATION SPACE TABLE
                'observation_space_detail': {
                    'type': 'Box(-Inf, Inf, (17,), float64)',
                    'observations': [
                        {'num': 0, 'observation': 'z-coordinate of front tip', 'min': '-Inf', 'max': 'Inf', 'name': 'rootz', 'joint': 'slide', 'unit': 'position (m)'},
                        {'num': 1, 'observation': 'angle of front tip', 'min': '-Inf', 'max': 'Inf', 'name': 'rooty', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 2, 'observation': 'angle of back thigh', 'min': '-Inf', 'max': 'Inf', 'name': 'bthigh', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 3, 'observation': 'angle of back shin', 'min': '-Inf', 'max': 'Inf', 'name': 'bshin', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 4, 'observation': 'angle of back foot', 'min': '-Inf', 'max': 'Inf', 'name': 'bfoot', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 5, 'observation': 'angle of front thigh', 'min': '-Inf', 'max': 'Inf', 'name': 'fthigh', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 6, 'observation': 'angle of front shin', 'min': '-Inf', 'max': 'Inf', 'name': 'fshin', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 7, 'observation': 'angle of front foot', 'min': '-Inf', 'max': 'Inf', 'name': 'ffoot', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 8, 'observation': 'velocity of x-coordinate of front tip', 'min': '-Inf', 'max': 'Inf', 'name': 'rootx', 'joint': 'slide', 'unit': 'velocity (m/s)'},
                        {'num': 9, 'observation': 'velocity of z-coordinate of front tip', 'min': '-Inf', 'max': 'Inf', 'name': 'rootz', 'joint': 'slide', 'unit': 'velocity (m/s)'},
                        {'num': 10, 'observation': 'angular velocity of front tip', 'min': '-Inf', 'max': 'Inf', 'name': 'rooty', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 11, 'observation': 'angular velocity of back thigh', 'min': '-Inf', 'max': 'Inf', 'name': 'bthigh', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 12, 'observation': 'angular velocity of back shin', 'min': '-Inf', 'max': 'Inf', 'name': 'bshin', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 13, 'observation': 'angular velocity of back foot', 'min': '-Inf', 'max': 'Inf', 'name': 'bfoot', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 14, 'observation': 'angular velocity of front thigh', 'min': '-Inf', 'max': 'Inf', 'name': 'fthigh', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 15, 'observation': 'angular velocity of front shin', 'min': '-Inf', 'max': 'Inf', 'name': 'fshin', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 16, 'observation': 'angular velocity of front foot', 'min': '-Inf', 'max': 'Inf', 'name': 'ffoot', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'}
                    ],
                    'excluded': 'x-coordinate of front tip (rootx) is excluded by default but available in info'
                },
                
                # REWARD FUNCTION
                'reward_function': {
                    'formula': 'reward = forward_reward - ctrl_cost',
                    'forward_reward': 'w_forward x (dx/dt), where dx = x_after - x_before, dt = frame_skip x frametime (default: 5 x 0.01 = 0.05), w_forward = 1.0 (default)',
                    'ctrl_cost': 'w_control x ||action||^2_2, where w_control = 0.1 (default)',
                    'goal': 'Maximize forward velocity while minimizing control effort'
                },
                
                # EPISODE CONFIGURATION
                'episode_config': {
                    'termination': 'Never terminates (can run backward indefinitely)',
                    'truncation': '1000 timesteps (default)',
                    'starting_state': 'Random perturbations around initial pose (reset_noise_scale parameter)',
                    'solved_threshold': None  # No official threshold
                }
            },
            
            'InvertedPendulum-v5': {
                'name': 'InvertedPendulum-v5',
                'category': 'MuJoCo',
                'action_type': 'continuous',
                'action_dims': 1,
                'obs_type': 'continuous',
                'obs_dims': 4,
                'description': '''InvertedPendulum is the Cartpole environment based on the work of Barto, Sutton, and Anderson, but powered by the MuJoCo physics simulator.
This environment consists of a cart that can be moved linearly, with a pole attached to one end and having another end free.
The cart can be pushed left or right, and the goal is to balance the pole on top of the cart by applying forces to the cart.
Based on: Barto, Sutton, and Anderson "Neuronlike adaptive elements that can solve difficult learning control problems".''',
                'observation_info': '''Position of cart along linear surface, vertical angle of pole on cart, 
linear velocity of cart, angular velocity of pole. Total: 4 observations.''',
                'action_info': 'Force applied to the cart: continuous value in [-3, 3] Newtons',
                'difficulty': 'Easy',
                
                'action_space_detail': {
                    'type': 'Box(-3.0, 3.0, (1,), float32)',
                    'actions': [
                        {'num': 0, 'action': 'Force applied on the cart', 'min': -3, 'max': 3, 'name': 'slider', 'joint': 'slide', 'unit': 'Force (N)'}
                    ]
                },
                
                'observation_space_detail': {
                    'type': 'Box(-Inf, Inf, (4,), float64)',
                    'observations': [
                        {'num': 0, 'observation': 'position of the cart along the linear surface', 'min': '-Inf', 'max': 'Inf', 'name': 'slider', 'joint': 'slide', 'unit': 'position (m)'},
                        {'num': 1, 'observation': 'vertical angle of the pole on the cart', 'min': '-Inf', 'max': 'Inf', 'name': 'hinge', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 2, 'observation': 'linear velocity of the cart', 'min': '-Inf', 'max': 'Inf', 'name': 'slider', 'joint': 'slide', 'unit': 'velocity (m/s)'},
                        {'num': 3, 'observation': 'angular velocity of the pole on the cart', 'min': '-Inf', 'max': 'Inf', 'name': 'hinge', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'}
                    ]
                },
                
                'reward_info': {
                    'type': 'Dense - Survival Bonus',
                    'description': 'A reward of +1 is given for each timestep that the pole remains upright (angle within 0.2 radians of vertical).',
                    'components': [
                        {'name': 'alive_bonus', 'description': '+1 reward per timestep while pole angle < 0.2 rad'}
                    ]
                },
                
                'episode_config': {
                    'termination': 'Angle exceeds 0.2 radians or state becomes non-finite',
                    'truncation': '1000 timesteps (default)',
                    'starting_state': 'Uniform perturbations with reset_noise_scale=0.01',
                    'solved_threshold': 950.0
                }
            },
            
            'Hopper-v5': {
                'name': 'Hopper-v5',
                'category': 'MuJoCo',
                'action_type': 'continuous',
                'action_dims': 3,
                'obs_type': 'continuous',
                'obs_dims': 11,
                'description': '''Hopper is a two-dimensional one-legged figure consisting of four main body parts - the torso at the top, the thigh in the middle, the leg at the bottom, and a single foot on which the entire body rests.
The goal is to make hops that move in the forward (right) direction by applying torque to the three hinges that connect the four body parts.
Based on: Erez, Tassa, and Todorov "Infinite Horizon Model Predictive Control for Nonlinear Periodic Tasks".''',
                'observation_info': '''Z-coordinate of torso (height), angle of torso, angles of thigh/leg/foot joints,
velocities of x-coordinate and z-coordinate of torso, angular velocities of torso and all joints.
Total: 11 observations (x-coordinate excluded by default).''',
                'action_info': 'Torques for 3 joints: Thigh joint, Leg joint, Foot joint',
                'difficulty': 'Medium',
                
                # DETAILED ACTION SPACE TABLE
                'action_space_detail': {
                    'type': 'Box(-1, 1, (3,), float32)',
                    'actions': [
                        {'num': 0, 'action': 'Torque applied on the thigh rotor', 'min': -1, 'max': 1, 'name': 'thigh_joint', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 1, 'action': 'Torque applied on the leg rotor', 'min': -1, 'max': 1, 'name': 'leg_joint', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 2, 'action': 'Torque applied on the foot rotor', 'min': -1, 'max': 1, 'name': 'foot_joint', 'joint': 'hinge', 'unit': 'torque (N m)'}
                    ]
                },
                
                # DETAILED OBSERVATION SPACE TABLE
                'observation_space_detail': {
                    'type': 'Box(-Inf, Inf, (11,), float64)',
                    'observations': [
                        {'num': 0, 'observation': 'z-coordinate of the torso (height of hopper)', 'min': '-Inf', 'max': 'Inf', 'name': 'rootz', 'joint': 'slide', 'unit': 'position (m)'},
                        {'num': 1, 'observation': 'angle of the torso', 'min': '-Inf', 'max': 'Inf', 'name': 'rooty', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 2, 'observation': 'angle of the thigh joint', 'min': '-Inf', 'max': 'Inf', 'name': 'thigh_joint', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 3, 'observation': 'angle of the leg joint', 'min': '-Inf', 'max': 'Inf', 'name': 'leg_joint', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 4, 'observation': 'angle of the foot joint', 'min': '-Inf', 'max': 'Inf', 'name': 'foot_joint', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 5, 'observation': 'velocity of the x-coordinate of the torso', 'min': '-Inf', 'max': 'Inf', 'name': 'rootx', 'joint': 'slide', 'unit': 'velocity (m/s)'},
                        {'num': 6, 'observation': 'velocity of the z-coordinate (height) of the torso', 'min': '-Inf', 'max': 'Inf', 'name': 'rootz', 'joint': 'slide', 'unit': 'velocity (m/s)'},
                        {'num': 7, 'observation': 'angular velocity of the angle of the torso', 'min': '-Inf', 'max': 'Inf', 'name': 'rooty', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 8, 'observation': 'angular velocity of the thigh hinge', 'min': '-Inf', 'max': 'Inf', 'name': 'thigh_joint', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 9, 'observation': 'angular velocity of the leg hinge', 'min': '-Inf', 'max': 'Inf', 'name': 'leg_joint', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 10, 'observation': 'angular velocity of the foot hinge', 'min': '-Inf', 'max': 'Inf', 'name': 'foot_joint', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'}
                    ],
                    'excluded': 'x-coordinate of torso (rootx) is excluded by default but available in info'
                },
                
                # REWARD FUNCTION
                'reward_function': {
                    'formula': 'reward = healthy_reward + forward_reward - ctrl_cost',
                    'healthy_reward': 'Fixed reward of 1.0 for each timestep the Hopper is healthy (z in [0.7, infinity], angle in [-0.2, 0.2])',
                    'forward_reward': 'w_forward x (dx/dt), where dx = x_after - x_before, dt = frame_skip x frametime (default: 4 x 0.002 = 0.008), w_forward = 1.0 (default)',
                    'ctrl_cost': 'w_control x ||action||^2_2, where w_control = 0.001 (default)',
                    'goal': 'Make hops that move forward while staying healthy and minimizing control effort'
                },
                
                # EPISODE CONFIGURATION
                'episode_config': {
                    'termination': 'Terminates if unhealthy (z-coordinate not in [0.7, infinity], angle not in [-0.2, 0.2], or state not in [-100, 100])',
                    'truncation': '1000 timesteps (default)',
                    'starting_state': 'Initial position [0, 1.25, 0, 0, 0, 0] with random noise',
                    'solved_threshold': None  # No official threshold
                }
            },
            
            'Walker2d-v5': {
                'name': 'Walker2d-v5',
                'category': 'MuJoCo',
                'action_type': 'continuous',
                'action_dims': 6,
                'obs_type': 'continuous',
                'obs_dims': 17,
                'description': '''Walker2d is a two-dimensional bipedal robot consisting of seven main body parts - a single torso at the top (with the two legs splitting after the torso), two thighs in the middle below the torso, two legs below the thighs, and two feet attached to the legs on which the entire body rests.
The goal is to walk in the forward (right) direction by applying torque to the six hinges connecting the seven body parts.
This environment builds on the Hopper environment by adding another set of legs that allow the robot to walk forward instead of hop.''',
                'observation_info': '''Z-coordinate of torso (height), angle of torso, angles of thigh/leg/foot joints for both legs,
velocities of x-coordinate and z-coordinate of torso, angular velocities of torso and all joints.
Total: 17 observations (x-coordinate excluded by default).''',
                'action_info': 'Torques for 6 joints: Right thigh, Right leg, Right foot, Left thigh, Left leg, Left foot',
                'difficulty': 'Medium',
                
                # DETAILED ACTION SPACE TABLE
                'action_space_detail': {
                    'type': 'Box(-1, 1, (6,), float32)',
                    'actions': [
                        {'num': 0, 'action': 'Torque applied on the thigh rotor', 'min': -1, 'max': 1, 'name': 'thigh_joint', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 1, 'action': 'Torque applied on the leg rotor', 'min': -1, 'max': 1, 'name': 'leg_joint', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 2, 'action': 'Torque applied on the foot rotor', 'min': -1, 'max': 1, 'name': 'foot_joint', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 3, 'action': 'Torque applied on the left thigh rotor', 'min': -1, 'max': 1, 'name': 'thigh_left_joint', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 4, 'action': 'Torque applied on the left leg rotor', 'min': -1, 'max': 1, 'name': 'leg_left_joint', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 5, 'action': 'Torque applied on the left foot rotor', 'min': -1, 'max': 1, 'name': 'foot_left_joint', 'joint': 'hinge', 'unit': 'torque (N m)'}
                    ]
                },
                
                # DETAILED OBSERVATION SPACE TABLE
                'observation_space_detail': {
                    'type': 'Box(-Inf, Inf, (17,), float64)',
                    'observations': [
                        {'num': 0, 'observation': 'z-coordinate of the torso (height of Walker2d)', 'min': '-Inf', 'max': 'Inf', 'name': 'rootz', 'joint': 'slide', 'unit': 'position (m)'},
                        {'num': 1, 'observation': 'angle of the torso', 'min': '-Inf', 'max': 'Inf', 'name': 'rooty', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 2, 'observation': 'angle of the thigh joint', 'min': '-Inf', 'max': 'Inf', 'name': 'thigh_joint', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 3, 'observation': 'angle of the leg joint', 'min': '-Inf', 'max': 'Inf', 'name': 'leg_joint', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 4, 'observation': 'angle of the foot joint', 'min': '-Inf', 'max': 'Inf', 'name': 'foot_joint', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 5, 'observation': 'angle of the left thigh joint', 'min': '-Inf', 'max': 'Inf', 'name': 'thigh_left_joint', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 6, 'observation': 'angle of the left leg joint', 'min': '-Inf', 'max': 'Inf', 'name': 'leg_left_joint', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 7, 'observation': 'angle of the left foot joint', 'min': '-Inf', 'max': 'Inf', 'name': 'foot_left_joint', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 8, 'observation': 'velocity of the x-coordinate of the torso', 'min': '-Inf', 'max': 'Inf', 'name': 'rootx', 'joint': 'slide', 'unit': 'velocity (m/s)'},
                        {'num': 9, 'observation': 'velocity of the z-coordinate (height) of the torso', 'min': '-Inf', 'max': 'Inf', 'name': 'rootz', 'joint': 'slide', 'unit': 'velocity (m/s)'},
                        {'num': 10, 'observation': 'angular velocity of the angle of the torso', 'min': '-Inf', 'max': 'Inf', 'name': 'rooty', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 11, 'observation': 'angular velocity of the thigh hinge', 'min': '-Inf', 'max': 'Inf', 'name': 'thigh_joint', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 12, 'observation': 'angular velocity of the leg hinge', 'min': '-Inf', 'max': 'Inf', 'name': 'leg_joint', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 13, 'observation': 'angular velocity of the foot hinge', 'min': '-Inf', 'max': 'Inf', 'name': 'foot_joint', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 14, 'observation': 'angular velocity of the thigh hinge', 'min': '-Inf', 'max': 'Inf', 'name': 'thigh_left_joint', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 15, 'observation': 'angular velocity of the leg hinge', 'min': '-Inf', 'max': 'Inf', 'name': 'leg_left_joint', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 16, 'observation': 'angular velocity of the foot hinge', 'min': '-Inf', 'max': 'Inf', 'name': 'foot_left_joint', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'}
                    ],
                    'excluded': 'x-coordinate of torso (rootx) is excluded by default but available in info'
                },
                
                # REWARD FUNCTION
                'reward_function': {
                    'formula': 'reward = healthy_reward + forward_reward - ctrl_cost',
                    'healthy_reward': 'Fixed reward of 1.0 for each timestep the Walker2d is alive',
                    'forward_reward': 'w_forward x (dx/dt), where dx = x_after - x_before, dt = frame_skip x frametime (default: 4 x 0.002 = 0.008), w_forward = 1.0 (default)',
                    'ctrl_cost': 'w_control x ||action||^2_2, where w_control = 0.001 (default)',
                    'goal': 'Walk forward while staying healthy and minimizing control effort'
                },
                
                # EPISODE CONFIGURATION
                'episode_config': {
                    'termination': 'Terminates if unhealthy (z-coordinate not in [0.8, 2.0], angle not in [-1, 1], or state not finite)',
                    'truncation': '1000 timesteps (default)',
                    'starting_state': 'Initial position [0, 1.25, 0, 0, 0, 0, 0, 0, 0] with random noise',
                    'solved_threshold': None  # No official threshold
                }
            },
            
            'Humanoid-v5': {
                'name': 'Humanoid-v5',
                'category': 'MuJoCo',
                'action_type': 'continuous',
                'action_dims': 17,
                'obs_type': 'continuous',
                'obs_dims': 348,
                'description': '''Humanoid is a 3D bipedal robot designed to simulate a human. It has a torso (abdomen) with a pair of legs and arms, and a pair of tendons connecting the hips to the knees.
The legs each consist of three body parts (thigh, shin, foot), and the arms consist of two body parts (upper arm, forearm).
The goal of the environment is to walk forward as fast as possible without falling over.
Based on: Tassa, Erez and Todorov "Synthesis and stabilization of complex behaviors through online trajectory optimization".''',
                'observation_info': '''348 observations including: 22 position values (qpos), 23 velocities (qvel), 130 mass/inertia (cinert), 
78 center-of-mass velocities (cvel), 17 actuator forces (qfrc_actuator), 78 external forces (cfrc_ext).
Total: 348 observations (x-y coordinates excluded by default).''',
                'action_info': 'Torques for 17 joints: 3 abdomen joints, 6 right leg joints (hip x/z/y, knee), 6 left leg joints, 2 right arm joints (shoulders), 1 right elbow, 2 left arm joints (shoulders), 1 left elbow',
                'difficulty': 'Very Hard',
                
                # DETAILED ACTION SPACE TABLE  
                'action_space_detail': {
                    'type': 'Box(-0.4, 0.4, (17,), float32)',
                    'actions': [
                        {'num': 0, 'action': 'Torque applied on the hinge in the y-coordinate of the abdomen', 'min': -0.4, 'max': 0.4, 'name': 'abdomen_y', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 1, 'action': 'Torque applied on the hinge in the z-coordinate of the abdomen', 'min': -0.4, 'max': 0.4, 'name': 'abdomen_z', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 2, 'action': 'Torque applied on the hinge in the x-coordinate of the abdomen', 'min': -0.4, 'max': 0.4, 'name': 'abdomen_x', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 3, 'action': 'Torque applied on the rotor between torso/abdomen and the right hip (x-coordinate)', 'min': -0.4, 'max': 0.4, 'name': 'right_hip_x', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 4, 'action': 'Torque applied on the rotor between torso/abdomen and the right hip (z-coordinate)', 'min': -0.4, 'max': 0.4, 'name': 'right_hip_z', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 5, 'action': 'Torque applied on the rotor between torso/abdomen and the right hip (y-coordinate)', 'min': -0.4, 'max': 0.4, 'name': 'right_hip_y', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 6, 'action': 'Torque applied on the rotor between the right hip/thigh and the right shin', 'min': -0.4, 'max': 0.4, 'name': 'right_knee', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 7, 'action': 'Torque applied on the rotor between torso/abdomen and the left hip (x-coordinate)', 'min': -0.4, 'max': 0.4, 'name': 'left_hip_x', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 8, 'action': 'Torque applied on the rotor between torso/abdomen and the left hip (z-coordinate)', 'min': -0.4, 'max': 0.4, 'name': 'left_hip_z', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 9, 'action': 'Torque applied on the rotor between torso/abdomen and the left hip (y-coordinate)', 'min': -0.4, 'max': 0.4, 'name': 'left_hip_y', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 10, 'action': 'Torque applied on the rotor between the left hip/thigh and the left shin', 'min': -0.4, 'max': 0.4, 'name': 'left_knee', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 11, 'action': 'Torque applied on the rotor between the torso and right upper arm (coordinate -1)', 'min': -0.4, 'max': 0.4, 'name': 'right_shoulder1', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 12, 'action': 'Torque applied on the rotor between the torso and right upper arm (coordinate -2)', 'min': -0.4, 'max': 0.4, 'name': 'right_shoulder2', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 13, 'action': 'Torque applied on the rotor between the right upper arm and right lower arm', 'min': -0.4, 'max': 0.4, 'name': 'right_elbow', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 14, 'action': 'Torque applied on the rotor between the torso and left upper arm (coordinate -1)', 'min': -0.4, 'max': 0.4, 'name': 'left_shoulder1', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 15, 'action': 'Torque applied on the rotor between the torso and left upper arm (coordinate -2)', 'min': -0.4, 'max': 0.4, 'name': 'left_shoulder2', 'joint': 'hinge', 'unit': 'torque (N m)'},
                        {'num': 16, 'action': 'Torque applied on the rotor between the left upper arm and left lower arm', 'min': -0.4, 'max': 0.4, 'name': 'left_elbow', 'joint': 'hinge', 'unit': 'torque (N m)'}
                    ]
                },
                
                # DETAILED OBSERVATION SPACE TABLE (first 45 elements - position and velocity)
                'observation_space_detail': {
                    'type': 'Box(-Inf, Inf, (348,), float64)',
                    'observations': [
                        {'num': 0, 'observation': 'z-coordinate of the torso (centre)', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'position (m)'},
                        {'num': 1, 'observation': 'w-orientation of the torso (centre)', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'angle (rad)'},
                        {'num': 2, 'observation': 'x-orientation of the torso (centre)', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'angle (rad)'},
                        {'num': 3, 'observation': 'y-orientation of the torso (centre)', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'angle (rad)'},
                        {'num': 4, 'observation': 'z-orientation of the torso (centre)', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'angle (rad)'},
                        {'num': 5, 'observation': 'z-angle of the abdomen (in lower_waist)', 'min': '-Inf', 'max': 'Inf', 'name': 'abdomen_z', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 6, 'observation': 'y-angle of the abdomen (in lower_waist)', 'min': '-Inf', 'max': 'Inf', 'name': 'abdomen_y', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 7, 'observation': 'x-angle of the abdomen (in pelvis)', 'min': '-Inf', 'max': 'Inf', 'name': 'abdomen_x', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 8, 'observation': 'x-coordinate of angle between pelvis and right hip (in right_thigh)', 'min': '-Inf', 'max': 'Inf', 'name': 'right_hip_x', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 9, 'observation': 'z-coordinate of angle between pelvis and right hip (in right_thigh)', 'min': '-Inf', 'max': 'Inf', 'name': 'right_hip_z', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 10, 'observation': 'y-coordinate of angle between pelvis and right hip (in right_thigh)', 'min': '-Inf', 'max': 'Inf', 'name': 'right_hip_y', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 11, 'observation': 'angle between right hip and the right shin (in right_knee)', 'min': '-Inf', 'max': 'Inf', 'name': 'right_knee', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 12, 'observation': 'x-coordinate of angle between pelvis and left hip (in left_thigh)', 'min': '-Inf', 'max': 'Inf', 'name': 'left_hip_x', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 13, 'observation': 'z-coordinate of angle between pelvis and left hip (in left_thigh)', 'min': '-Inf', 'max': 'Inf', 'name': 'left_hip_z', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 14, 'observation': 'y-coordinate of angle between pelvis and left hip (in left_thigh)', 'min': '-Inf', 'max': 'Inf', 'name': 'left_hip_y', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 15, 'observation': 'angle between left hip and the left shin (in left_knee)', 'min': '-Inf', 'max': 'Inf', 'name': 'left_knee', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 16, 'observation': 'coordinate-1 (multi-axis) angle between torso and right arm (in right_upper_arm)', 'min': '-Inf', 'max': 'Inf', 'name': 'right_shoulder1', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 17, 'observation': 'coordinate-2 (multi-axis) angle between torso and right arm (in right_upper_arm)', 'min': '-Inf', 'max': 'Inf', 'name': 'right_shoulder2', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 18, 'observation': 'angle between right upper arm and right_lower_arm', 'min': '-Inf', 'max': 'Inf', 'name': 'right_elbow', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 19, 'observation': 'coordinate-1 (multi-axis) angle between torso and left arm (in left_upper_arm)', 'min': '-Inf', 'max': 'Inf', 'name': 'left_shoulder1', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 20, 'observation': 'coordinate-2 (multi-axis) angle between torso and left arm (in left_upper_arm)', 'min': '-Inf', 'max': 'Inf', 'name': 'left_shoulder2', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 21, 'observation': 'angle between left upper arm and left_lower_arm', 'min': '-Inf', 'max': 'Inf', 'name': 'left_elbow', 'joint': 'hinge', 'unit': 'angle (rad)'},
                        {'num': 22, 'observation': 'x-coordinate velocity of the torso (centre)', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'velocity (m/s)'},
                        {'num': 23, 'observation': 'y-coordinate velocity of the torso (centre)', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'velocity (m/s)'},
                        {'num': 24, 'observation': 'z-coordinate velocity of the torso (centre)', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'velocity (m/s)'},
                        {'num': 25, 'observation': 'x-coordinate angular velocity of the torso (centre)', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'angular velocity (rad/s)'},
                        {'num': 26, 'observation': 'y-coordinate angular velocity of the torso (centre)', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'angular velocity (rad/s)'},
                        {'num': 27, 'observation': 'z-coordinate angular velocity of the torso (centre)', 'min': '-Inf', 'max': 'Inf', 'name': 'root', 'joint': 'free', 'unit': 'angular velocity (rad/s)'},
                        {'num': 28, 'observation': 'z-coordinate of angular velocity of the abdomen (in lower_waist)', 'min': '-Inf', 'max': 'Inf', 'name': 'abdomen_z', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 29, 'observation': 'y-coordinate of angular velocity of the abdomen (in lower_waist)', 'min': '-Inf', 'max': 'Inf', 'name': 'abdomen_y', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 30, 'observation': 'x-coordinate of angular velocity of the abdomen (in pelvis)', 'min': '-Inf', 'max': 'Inf', 'name': 'abdomen_x', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 31, 'observation': 'x-coordinate of the angular velocity of the angle between pelvis and right hip (in right_thigh)', 'min': '-Inf', 'max': 'Inf', 'name': 'right_hip_x', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 32, 'observation': 'z-coordinate of the angular velocity of the angle between pelvis and right hip (in right_thigh)', 'min': '-Inf', 'max': 'Inf', 'name': 'right_hip_z', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 33, 'observation': 'y-coordinate of the angular velocity of the angle between pelvis and right hip (in right_thigh)', 'min': '-Inf', 'max': 'Inf', 'name': 'right_hip_y', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 34, 'observation': 'angular velocity of the angle between right hip and the right shin (in right_knee)', 'min': '-Inf', 'max': 'Inf', 'name': 'right_knee', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 35, 'observation': 'x-coordinate of the angular velocity of the angle between pelvis and left hip (in left_thigh)', 'min': '-Inf', 'max': 'Inf', 'name': 'left_hip_x', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 36, 'observation': 'z-coordinate of the angular velocity of the angle between pelvis and left hip (in left_thigh)', 'min': '-Inf', 'max': 'Inf', 'name': 'left_hip_z', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 37, 'observation': 'y-coordinate of the angular velocity of the angle between pelvis and left hip (in left_thigh)', 'min': '-Inf', 'max': 'Inf', 'name': 'left_hip_y', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 38, 'observation': 'angular velocity of the angle between left hip and the left shin (in left_knee)', 'min': '-Inf', 'max': 'Inf', 'name': 'left_knee', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 39, 'observation': 'coordinate-1 (multi-axis) of the angular velocity of the angle between torso and right arm (in right_upper_arm)', 'min': '-Inf', 'max': 'Inf', 'name': 'right_shoulder1', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 40, 'observation': 'coordinate-2 (multi-axis) of the angular velocity of the angle between torso and right arm (in right_upper_arm)', 'min': '-Inf', 'max': 'Inf', 'name': 'right_shoulder2', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 41, 'observation': 'angular velocity of the angle between right upper arm and right_lower_arm', 'min': '-Inf', 'max': 'Inf', 'name': 'right_elbow', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 42, 'observation': 'coordinate-1 (multi-axis) of the angular velocity of the angle between torso and left arm (in left_upper_arm)', 'min': '-Inf', 'max': 'Inf', 'name': 'left_shoulder1', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 43, 'observation': 'coordinate-2 (multi-axis) of the angular velocity of the angle between torso and left arm (in left_upper_arm)', 'min': '-Inf', 'max': 'Inf', 'name': 'left_shoulder2', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'},
                        {'num': 44, 'observation': 'angular velocity of the angle between left upper arm and left_lower_arm', 'min': '-Inf', 'max': 'Inf', 'name': 'left_elbow', 'joint': 'hinge', 'unit': 'angular velocity (rad/s)'}
                        # Plus 130 cinert elements (mass and inertia), 78 cvel elements (center of mass velocity),
                        # 17 qfrc_actuator elements (actuator forces), and 78 cfrc_ext elements (external forces)
                    ],
                    'excluded': 'x-coordinate and y-coordinate of torso (excluded by default but available in info)',
                    'note': 'Total 348 observations: 45 position/velocity + 130 cinert + 78 cvel + 17 qfrc_actuator + 78 cfrc_ext'
                },
                
                # REWARD FUNCTION
                'reward_function': {
                    'formula': 'reward = healthy_reward + forward_reward - ctrl_cost - contact_cost',
                    'healthy_reward': 'Fixed reward of 5.0 for each timestep the Humanoid is healthy (z-coordinate in [1.0, 2.0])',
                    'forward_reward': 'w_forward x (dx/dt), where dx = x_after - x_before, dt = frame_skip x frametime (default: 5 x 0.003 = 0.015), w_forward = 1.25 (default)',
                    'ctrl_cost': 'w_control x ||action||^2_2, where w_control = 0.1 (default)',
                    'contact_cost': 'w_contact x clamp(contact_cost_range, ||F_contact||^2_2), where w_contact = 5e-7 (default)',
                    'goal': 'Walk forward as fast as possible without falling over while minimizing control effort and contact forces'
                },
                
                # EPISODE CONFIGURATION
                'episode_config': {
                    'termination': 'Terminates if unhealthy (z-coordinate not in [1.0, 2.0])',
                    'truncation': '1000 timesteps (default)',
                    'starting_state': 'Initial position [0, 0, 1.4, 1, 0, ..., 0] with random noise',
                    'solved_threshold': None  # No official threshold
                }
            },
            
            # ========== TOY TEXT ==========
            'FrozenLake-v1': {
                'name': 'FrozenLake-v1',
                'category': 'Toy Text',
                'action_type': 'discrete',
                'action_dims': 4,
                'obs_type': 'discrete',
                'obs_dims': 16,
                'description': 'Navigate a frozen lake to reach the goal without falling into holes. The ice is slippery.',
                'observation_info': 'Current position on 4x4 grid (16 states)',
                'action_info': '0: Left, 1: Down, 2: Right, 3: Up',
                'difficulty': 'Easy'
            },
            
            'Taxi-v3': {
                'name': 'Taxi-v3',
                'category': 'Toy Text',
                'action_type': 'discrete',
                'action_dims': 6,
                'obs_type': 'discrete',
                'obs_dims': 500,
                'description': 'Navigate a taxi to pick up and drop off passengers at designated locations.',
                'observation_info': 'Taxi location, Passenger location, Destination (500 states)',
                'action_info': '0: South, 1: North, 2: East, 3: West, 4: Pick up, 5: Drop off',
                'difficulty': 'Medium'
            },
            
            'CliffWalking-v0': {
                'name': 'CliffWalking-v0',
                'category': 'Toy Text',
                'action_type': 'discrete',
                'action_dims': 4,
                'obs_type': 'discrete',
                'obs_dims': 48,
                'description': 'Navigate from start to goal on a grid while avoiding a cliff that causes large penalty.',
                'observation_info': 'Current position on 4x12 grid (48 states)',
                'action_info': '0: Up, 1: Right, 2: Down, 3: Left',
                'difficulty': 'Easy'
            },
        }
    
    def get_available_environments(self) -> List[str]:
        """
        Get list of all available pre-loaded environments
        
        Returns:
            Sorted list of environment names
        """
        return sorted(self.env_database.keys())
    
    def get_environment_info(self, env_name: str) -> Dict:
        """
        Get detailed information about an environment
        
        Args:
            env_name: Name of the Gymnasium environment
            
        Returns:
            Dictionary with environment information
        """
        if env_name in self.env_database:
            return self.env_database[env_name]
        
        # Fallback: try to get info from Gymnasium directly
        try:
            env = gym.make(env_name)
            action_type = 'discrete' if hasattr(env.action_space, 'n') else 'continuous'
            action_dims = env.action_space.n if action_type == 'discrete' else env.action_space.shape[0]
            obs_dims = env.observation_space.shape[0] if hasattr(env.observation_space, 'shape') else 0
            env.close()
            
            return {
                'name': env_name,
                'category': 'Other',
                'action_type': action_type,
                'action_dims': action_dims,
                'obs_type': 'continuous',
                'obs_dims': obs_dims,
                'description': f'Gymnasium environment: {env_name}',
                'observation_info': 'Environment-specific observations',
                'action_info': 'Environment-specific actions',
                'difficulty': 'Unknown'
            }
        except Exception as e:
            return {
                'name': env_name,
                'error': str(e),
                'action_type': 'unknown',
                'action_dims': 0,
                'obs_type': 'unknown',
                'obs_dims': 0,
                'description': f'Error loading environment: {env_name}'
            }
    
    def display_environment_menu(self) -> str:
        """
        Display interactive menu for environment selection
        
        Returns:
            Selected environment name
        """
        print("\n" + "="*80)
        print("AVAILABLE GYMNASIUM ENVIRONMENTS")
        print("="*80)
        
        # Group by category
        categories = {}
        for env_name, env_info in self.env_database.items():
            category = env_info['category']
            if category not in categories:
                categories[category] = []
            categories[category].append(env_name)
        
        idx = 1
        env_map = {}
        
        for category in sorted(categories.keys()):
            print(f"\n{category}:")
            for env_name in sorted(categories[category]):
                env_info = self.env_database[env_name]
                difficulty = env_info.get('difficulty', 'Unknown')
                print(f"  {idx}. {env_name:<30} [{difficulty}]")
                env_map[idx] = env_name
                idx += 1
        
        print("\n" + "="*80)
        
        while True:
            try:
                choice = int(input(f"Select environment (1-{len(env_map)}): "))
                if choice in env_map:
                    selected = env_map[choice]
                    info = self.get_environment_info(selected)
                    
                    print(f"\n{'='*80}")
                    print(f"SELECTED: {selected}")
                    print(f"{'='*80}")
                    print(f"Category: {info['category']}")
                    print(f"Difficulty: {info.get('difficulty', 'Unknown')}")
                    print(f"Action Space: {info['action_type']} ({info['action_dims']} dims)")
                    print(f"  -> {info.get('action_info', 'N/A')}")
                    print(f"Observation Space: {info['obs_type']} ({info['obs_dims']} dims)")
                    print(f"  -> {info.get('observation_info', 'N/A')}")
                    print(f"\nDescription:")
                    print(f"  {info['description']}")
                    print(f"{'='*80}\n")
                    
                    confirm = input("Confirm selection? (y/n): ").lower()
                    if confirm == 'y':
                        return selected
                else:
                    print("Invalid selection. Try again.")
            except ValueError:
                print("Please enter a number.")
            except KeyboardInterrupt:
                print("\nExiting...")
                exit(0)