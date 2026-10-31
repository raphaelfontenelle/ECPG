#!/usr/bin/env python3
"""
Teste de hiperparÃ¢metros PPO para Swimmer-v5
Objetivo: encontrar config que atinja reward > 300
"""

import os
import sys
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.callbacks import BaseCallback

class ProgressCallback(BaseCallback):
    def __init__(self, total_timesteps, verbose=1):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.last_print = 0
        self.print_freq = total_timesteps // 10
        
    def _on_step(self):
        if self.num_timesteps - self.last_print >= self.print_freq:
            progress = (self.num_timesteps / self.total_timesteps) * 100
            print(f"  [{progress:5.1f}%] {self.num_timesteps:,} / {self.total_timesteps:,}")
            self.last_print = self.num_timesteps
        return True

# ConfiguraÃ§Ãµes para testar
CONFIGS = {
    "config_1": {
        "name": "Original (baseline)",
        "total_timesteps": 3_000_000,
        "policy_kwargs": dict(net_arch=[512, 512]),
        "learning_rate": 1e-4,
        "n_steps": 4096,
        "batch_size": 256,
        "n_epochs": 20,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,
        "n_envs": 8,
        "use_vec_normalize": True,
    },
    "config_2": {
        "name": "Mais timesteps + rede menor",
        "total_timesteps": 5_000_000,
        "policy_kwargs": dict(net_arch=[256, 256]),
        "learning_rate": 3e-4,
        "n_steps": 2048,
        "batch_size": 64,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.0,
        "n_envs": 8,
        "use_vec_normalize": True,
    },
    "config_3": {
        "name": "Sem VecNormalize",
        "total_timesteps": 5_000_000,
        "policy_kwargs": dict(net_arch=[256, 256]),
        "learning_rate": 3e-4,
        "n_steps": 2048,
        "batch_size": 64,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.0,
        "n_envs": 8,
        "use_vec_normalize": False,
    },
    "config_4": {
        "name": "RL Zoo style",
        "total_timesteps": 1_000_000,
        "policy_kwargs": dict(net_arch=[64, 64]),
        "learning_rate": 1e-3,
        "n_steps": 2048,
        "batch_size": 32,
        "n_epochs": 10,
        "gamma": 0.9999,
        "gae_lambda": 0.95,
        "clip_range": 0.1,
        "ent_coef": 0.0,
        "n_envs": 1,
        "use_vec_normalize": True,
    },
}

def train_and_evaluate(config_name, config):
    print(f"\n{'='*60}")
    print(f"Testing: {config['name']}")
    print(f"{'='*60}")
    
    env = make_vec_env("Swimmer-v5", n_envs=config["n_envs"])
    
    if config["use_vec_normalize"]:
        env = VecNormalize(env, norm_obs=True, norm_reward=True)
    
    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs=config["policy_kwargs"],
        learning_rate=config["learning_rate"],
        n_steps=config["n_steps"],
        batch_size=config["batch_size"],
        n_epochs=config["n_epochs"],
        gamma=config["gamma"],
        gae_lambda=config["gae_lambda"],
        clip_range=config["clip_range"],
        ent_coef=config["ent_coef"],
        verbose=0,
    )
    
    callback = ProgressCallback(config["total_timesteps"])
    model.learn(total_timesteps=config["total_timesteps"], callback=callback)
    
    # Avaliar
    eval_env = make_vec_env("Swimmer-v5", n_envs=1)
    if config["use_vec_normalize"]:
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)
        eval_env.obs_rms = env.obs_rms
        
    rewards, _ = evaluate_policy(model, eval_env, n_eval_episodes=21, return_episode_rewards=True)
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    
    print(f"\nResult: {mean_reward:.2f} +/- {std_reward:.2f}")
    
    env.close()
    eval_env.close()
    
    return mean_reward, std_reward

if __name__ == "__main__":
    if len(sys.argv) > 1:
        config_name = sys.argv[1]
        if config_name in CONFIGS:
            result = train_and_evaluate(config_name, CONFIGS[config_name])
            print(f"\nFinal: {result[0]:.2f} +/- {result[1]:.2f}")
        else:
            print(f"Config not found: {config_name}")
            print(f"Available: {list(CONFIGS.keys())}")
    else:
        print("Usage: python test_ppo_swimmer.py <config_name>")
        print(f"Available configs: {list(CONFIGS.keys())}")
