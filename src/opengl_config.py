"""
OpenGL Configuration - Auto-detects system and environment
Supports: macOS (GLFW), Linux (EGL for MuJoCo), Box2D environments (native)
"""

import os
import platform


# MUJOCO environments that need MUJOCO_GL configuration
MUJOCO_ENVIRONMENTS = [
    'Reacher', 'Ant', 'HalfCheetah', 'Hopper', 'Humanoid', 
    'Walker2d', 'Swimmer', 'InvertedPendulum', 'InvertedDoublePendulum',
    'Pusher', 'Thrower', 'Striker'
]

# Box2D/Pygame environments that should NOT configure MUJOCO_GL
BOX2D_ENVIRONMENTS = [
    'LunarLander', 'BipedalWalker', 'CarRacing'
]


def is_mujoco_env(env_name):
    """Check if environment uses MuJoCo physics"""
    for mujoco_env in MUJOCO_ENVIRONMENTS:
        if mujoco_env in env_name:
            return True
    return False


def is_box2d_env(env_name):
    """Check if environment uses Box2D physics"""
    for box2d_env in BOX2D_ENVIRONMENTS:
        if box2d_env in env_name:
            return True
    return False


def configure_rendering(env_name=None):
    """
    Configure rendering based on system and environment type
    
    Args:
        env_name: Name of the environment (e.g., 'LunarLander-v3', 'Reacher-v5')
                 If None, will configure for MuJoCo by default
    """
    system = platform.system()
    
    # Determine environment type
    if env_name:
        if is_box2d_env(env_name):
            print(f"[OPENGL CONFIG] Box2D environment detected: {env_name}", flush=True)
            print("[OPENGL CONFIG]  Using native Pygame rendering (no MUJOCO_GL)", flush=True)
            # Don't set MUJOCO_GL for Box2D environments
            return
        elif is_mujoco_env(env_name):
            print(f"[OPENGL CONFIG] MuJoCo environment detected: {env_name}", flush=True)
        else:
            print(f"[OPENGL CONFIG] Unknown environment: {env_name}, assuming MuJoCo", flush=True)
    
    # Configure based on system
    if system == 'Darwin':
        # macOS - Use GLFW with Metal
        os.environ['MUJOCO_GL'] = 'glfw'
        os.environ['MUJOCO_METAL'] = '1'
        print("[OPENGL CONFIG]  Mac rendering configured (GLFW + Metal)", flush=True)
        
        # Check architecture
        import subprocess
        try:
            result = subprocess.run(['uname', '-m'], capture_output=True, text=True)
            arch = result.stdout.strip()
            if arch == 'arm64':
                print("[OPENGL CONFIG]  Apple Silicon detected (M1/M2/M3)", flush=True)
            else:
                print(f"[OPENGL CONFIG]  Intel Mac detected ({arch})", flush=True)
        except:
            pass
            
    elif system == 'Linux':
        # Linux - Use EGL for GPU-accelerated offscreen rendering
        os.environ['MUJOCO_GL'] = 'egl'
        os.environ['PYOPENGL_PLATFORM'] = 'egl'
        print("[OPENGL CONFIG]  Linux rendering configured (EGL)", flush=True)
        
        # Check for NVIDIA GPU
        try:
            import subprocess
            result = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], 
                                  capture_output=True, text=True, timeout=2)
            if result.returncode == 0:
                gpu_name = result.stdout.strip()
                print(f"[OPENGL CONFIG]  NVIDIA GPU detected: {gpu_name}", flush=True)
        except:
            pass
            
    else:
        print(f"[OPENGL CONFIG] Warning: Unknown system {system}, using default settings", flush=True)


# Auto-configure on import (for backward compatibility)
# Will use MuJoCo settings by default
configure_rendering()
