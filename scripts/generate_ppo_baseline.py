#!/usr/bin/env python3
"""
PPO BASELINE GENERATOR
======================
Treina PPO para ambientes especificados e gera:
1. Modelo treinado
2. Video de demonstracao (para pasta demos/)
3. Metricas detalhadas (JSON)
4. Relatorio de performance

Uso:
    python generate_ppo_baseline.py --env Reacher-v5
    python generate_ppo_baseline.py --env LunarLander-v3
    python generate_ppo_baseline.py --env HalfCheetah-v5
    python generate_ppo_baseline.py --all
"""

import os
import json
import argparse
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple, Optional

# Stable Baselines 3
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.vec_env import VecVideoRecorder, DummyVecEnv, VecNormalize

import gymnasium as gym


class ProgressCallback(BaseCallback):
    """Callback para mostrar progresso do treino"""
    
    def __init__(self, total_timesteps: int, verbose: int = 1):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.last_print = 0
        self.print_freq = total_timesteps // 20  # Print 20 vezes
        
    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_print >= self.print_freq:
            progress = (self.num_timesteps / self.total_timesteps) * 100
            print(f"  [{progress:5.1f}%] Timesteps: {self.num_timesteps:,} / {self.total_timesteps:,}")
            self.last_print = self.num_timesteps
        return True


# Configuracoes por ambiente
ENV_CONFIGS = {
    "Reacher-v5": {
        "total_timesteps": 500_000,
        "n_eval_episodes": 10,
        "eval_freq": 10_000,
        "policy_kwargs": dict(net_arch=[256, 256]),
        "learning_rate": 3e-4,
        "n_steps": 2048,
        "batch_size": 64,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "target_reward": -5.0,
        "solved_reward": -3.5,
        "use_vec_normalize": False,  # Reacher funciona bem sem
        "n_envs": 4,
    },
    "LunarLander-v3": {
        "total_timesteps": 300_000,
        "n_eval_episodes": 10,
        "eval_freq": 10_000,
        "policy_kwargs": dict(net_arch=[256, 256]),
        "learning_rate": 3e-4,
        "n_steps": 2048,
        "batch_size": 64,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "target_reward": 200.0,
        "solved_reward": 250.0,
        "use_vec_normalize": False,
        "n_envs": 4,
    },
    "InvertedPendulum-v5": {
        "total_timesteps": 100_000,
        "n_eval_episodes": 10,
        "eval_freq": 5_000,
        "policy_kwargs": dict(net_arch=[64, 64]),
        "learning_rate": 3e-4,
        "n_steps": 2048,
        "batch_size": 64,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "target_reward": 900.0,
        "solved_reward": 950.0,
        "use_vec_normalize": False,
        "n_envs": 4,
    },
    "HalfCheetah-v5": {
        # OTIMIZADO para HalfCheetah
        "total_timesteps": 5_000_000,       # Mais tempo (3M → 5M)
        "n_eval_episodes": 10,
        "eval_freq": 50_000,                # Eval menos frequente
        "policy_kwargs": dict(net_arch=[512, 512]),  # Rede maior (256 → 512)
        "learning_rate": 1e-4,              # LR menor = mais estável (3e-4 → 1e-4)
        "n_steps": 4096,                    # Mais steps (2048 → 4096)
        "batch_size": 256,                  # Batch maior (64 → 256)
        "n_epochs": 20,                     # Mais epochs (10 → 20)
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,                   # Entropy para exploração
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "target_reward": 3000.0,
        "solved_reward": 5000.0,
        "use_vec_normalize": True,          # CRUCIAL para MuJoCo!
        "n_envs": 8,                        # Mais ambientes paralelos
    },
}


def create_output_dirs(base_dir: str = "ppo_baselines") -> Dict[str, str]:
    """Cria diretorios de saida"""
    dirs = {
        "base": base_dir,
        "models": os.path.join(base_dir, "models"),
        "videos": os.path.join(base_dir, "videos"),
        "logs": os.path.join(base_dir, "logs"),
        "demos": "demos",
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


def train_ppo(env_name: str, dirs: Dict[str, str], verbose: int = 1) -> Tuple[PPO, Dict, Optional[str]]:
    """
    Treina PPO para o ambiente especificado
    
    Returns:
        model: Modelo treinado
        metrics: Dicionario com metricas de treino
        vecnorm_path: Caminho do VecNormalize stats (se usado)
    """
    print(f"\n{'='*70}")
    print(f"TREINANDO PPO PARA: {env_name}")
    print(f"{'='*70}")
    
    config = ENV_CONFIGS.get(env_name)
    if not config:
        raise ValueError(f"Ambiente nao suportado: {env_name}")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Criar ambiente de treino (vetorizado para eficiencia)
    print(f"\n[1/4] Criando ambiente...")
    n_envs = config.get("n_envs", 4)
    use_vec_normalize = config.get("use_vec_normalize", False)
    
    env = make_vec_env(env_name, n_envs=n_envs)
    
    vecnorm_path = None
    if use_vec_normalize:
        print(f"  Usando VecNormalize (norm_obs=True, norm_reward=True)")
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    
    # Criar ambiente de avaliacao
    eval_env = make_vec_env(env_name, n_envs=1)
    if use_vec_normalize:
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)
    
    # Callback de avaliacao
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=dirs["models"],
        log_path=dirs["logs"],
        eval_freq=config["eval_freq"],
        n_eval_episodes=config["n_eval_episodes"],
        deterministic=True,
        render=False,
        verbose=verbose
    )
    
    # Criar modelo PPO
    print(f"\n[2/4] Criando modelo PPO...")
    print(f"  - Timesteps: {config['total_timesteps']:,}")
    print(f"  - Learning rate: {config['learning_rate']}")
    print(f"  - Network: {config['policy_kwargs']['net_arch']}")
    print(f"  - Batch size: {config['batch_size']}")
    print(f"  - N steps: {config['n_steps']}")
    print(f"  - N epochs: {config['n_epochs']}")
    print(f"  - N envs: {n_envs}")
    print(f"  - VecNormalize: {use_vec_normalize}")
    
    # Construir kwargs do modelo
    model_kwargs = dict(
        learning_rate=config["learning_rate"],
        n_steps=config["n_steps"],
        batch_size=config["batch_size"],
        n_epochs=config["n_epochs"],
        gamma=config["gamma"],
        gae_lambda=config["gae_lambda"],
        clip_range=config["clip_range"],
        policy_kwargs=config["policy_kwargs"],
        verbose=0,
        tensorboard_log=dirs["logs"],
    )
    
    # Adicionar kwargs opcionais (para HalfCheetah)
    if "ent_coef" in config:
        model_kwargs["ent_coef"] = config["ent_coef"]
    if "vf_coef" in config:
        model_kwargs["vf_coef"] = config["vf_coef"]
    if "max_grad_norm" in config:
        model_kwargs["max_grad_norm"] = config["max_grad_norm"]
    
    model = PPO("MlpPolicy", env, **model_kwargs)
    
    # Treinar
    print(f"\n[3/4] Treinando PPO...")
    progress_callback = ProgressCallback(config["total_timesteps"])
    
    model.learn(
        total_timesteps=config["total_timesteps"],
        callback=[eval_callback, progress_callback],
        progress_bar=False,
    )
    
    print(f"  [100.0%] Treino completo!")
    
    # Sincronizar VecNormalize para avaliação
    if use_vec_normalize:
        eval_env.obs_rms = env.obs_rms
        eval_env.ret_rms = env.ret_rms
    
    # Avaliar modelo final
    print(f"\n[4/4] Avaliando modelo final...")
    mean_reward, std_reward = evaluate_policy(
        model, 
        eval_env, 
        n_eval_episodes=config["n_eval_episodes"],
        deterministic=True
    )
    
    print(f"\n  RESULTADO FINAL:")
    print(f"  - Mean Reward: {mean_reward:.2f} +/- {std_reward:.2f}")
    print(f"  - Target: {config['target_reward']}")
    print(f"  - Solved: {config['solved_reward']}")
    
    if mean_reward >= config["solved_reward"]:
        print(f"  - Status: EXCELENTE! (acima do solved)")
    elif mean_reward >= config["target_reward"]:
        print(f"  - Status: BOM (acima do target)")
    else:
        print(f"  - Status: PRECISA MAIS TREINO")
    
    # Salvar modelo
    model_path = os.path.join(dirs["models"], f"{env_name}_ppo_{timestamp}")
    model.save(model_path)
    print(f"\n  Modelo salvo: {model_path}.zip")
    
    # Salvar VecNormalize stats
    if use_vec_normalize:
        vecnorm_path = os.path.join(dirs["models"], f"{env_name}_vecnorm_{timestamp}.pkl")
        env.save(vecnorm_path)
        print(f"  VecNormalize salvo: {vecnorm_path}")
    
    # Coletar metricas
    metrics = {
        "environment": env_name,
        "algorithm": "PPO",
        "total_timesteps": config["total_timesteps"],
        "mean_reward": float(mean_reward),
        "std_reward": float(std_reward),
        "target_reward": config["target_reward"],
        "solved_reward": config["solved_reward"],
        "config": {
            "learning_rate": config["learning_rate"],
            "n_steps": config["n_steps"],
            "batch_size": config["batch_size"],
            "n_epochs": config["n_epochs"],
            "gamma": config["gamma"],
            "network": str(config["policy_kwargs"]["net_arch"]),
            "use_vec_normalize": use_vec_normalize,
            "n_envs": n_envs,
        },
        "timestamp": timestamp,
        "model_path": model_path + ".zip",
    }
    
    if vecnorm_path:
        metrics["vecnorm_path"] = vecnorm_path
    
    env.close()
    eval_env.close()
    
    return model, metrics, vecnorm_path


def record_demo_video(
    model: PPO, 
    env_name: str, 
    dirs: Dict[str, str],
    vecnorm_path: Optional[str] = None,
    n_episodes: int = 5,
    fps: int = 30
) -> Dict:
    """
    Grava video de demonstracao do agente treinado
    
    Returns:
        video_metrics: Metricas do video gravado
    """
    print(f"\n{'='*70}")
    print(f"GRAVANDO VIDEO DE DEMONSTRACAO: {env_name}")
    print(f"{'='*70}")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_name = f"{env_name}_ppo_demo"
    
    # Criar ambiente com gravacao
    env = gym.make(env_name, render_mode="rgb_array")
    
    # Se temos VecNormalize, precisamos usá-lo para normalizar observações
    use_vec_normalize = vecnorm_path is not None
    vec_env = None
    
    if use_vec_normalize:
        print(f"  Carregando VecNormalize de: {vecnorm_path}")
        # Criar ambiente vetorizado para carregar VecNormalize
        vec_env = DummyVecEnv([lambda: gym.make(env_name, render_mode="rgb_array")])
        vec_env = VecNormalize.load(vecnorm_path, vec_env)
        vec_env.training = False
        vec_env.norm_reward = False
    
    episode_rewards = []
    episode_lengths = []
    total_frames = 0
    
    # Gravar episodios
    frames = []
    
    print(f"\n  Gravando {n_episodes} episodios...")
    
    for ep in range(n_episodes):
        if use_vec_normalize:
            obs = vec_env.reset()
        else:
            obs, info = env.reset()
            
        done = False
        truncated = False
        ep_reward = 0
        ep_length = 0
        
        while not (done or truncated):
            # Capturar frame
            if use_vec_normalize:
                frame = vec_env.render()
            else:
                frame = env.render()
            frames.append(frame)
            
            # Acao do modelo
            if use_vec_normalize:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, info = vec_env.step(action)
                reward = reward[0]
                done = done[0]
            else:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, truncated, info = env.step(action)
            
            ep_reward += reward
            ep_length += 1
            total_frames += 1
        
        episode_rewards.append(float(ep_reward))
        episode_lengths.append(ep_length)
        print(f"    Episodio {ep+1}/{n_episodes}: Reward = {ep_reward:.2f}, Steps = {ep_length}")
    
    if use_vec_normalize:
        vec_env.close()
    else:
        env.close()
    
    # Salvar video usando imageio
    print(f"\n  Salvando video...")
    
    try:
        import imageio
        
        # Salvar na pasta de videos do baseline
        video_path_baseline = os.path.join(dirs["videos"], f"{video_name}_{timestamp}.mp4")
        imageio.mimsave(video_path_baseline, frames, fps=fps)
        print(f"    Video baseline: {video_path_baseline}")
        
        # Salvar na pasta demos (para uso no ECPG)
        demo_video_path = os.path.join(dirs["demos"], f"{env_name}_demo.mp4")
        imageio.mimsave(demo_video_path, frames, fps=fps)
        print(f"    Video demo: {demo_video_path}")
        
    except ImportError:
        print("  AVISO: imageio nao instalado. Instalando...")
        os.system("pip install imageio[ffmpeg] --quiet")
        import imageio
        
        video_path_baseline = os.path.join(dirs["videos"], f"{video_name}_{timestamp}.mp4")
        imageio.mimsave(video_path_baseline, frames, fps=fps)
        
        demo_video_path = os.path.join(dirs["demos"], f"{env_name}_demo.mp4")
        imageio.mimsave(demo_video_path, frames, fps=fps)
    
    # Calcular metricas
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    
    video_metrics = {
        "environment": env_name,
        "algorithm": "PPO",
        "n_episodes": n_episodes,
        "fps": fps,
        "total_frames": total_frames,
        "episode_rewards": episode_rewards,
        "episode_lengths": episode_lengths,
        "mean_reward": float(mean_reward),
        "std_reward": float(std_reward),
        "timestamp": timestamp,
        "video_path": demo_video_path,
    }
    
    print(f"\n  METRICAS DO VIDEO:")
    print(f"  - Episodes: {n_episodes}")
    print(f"  - Mean Reward: {mean_reward:.2f} +/- {std_reward:.2f}")
    print(f"  - Total Frames: {total_frames}")
    
    return video_metrics


def save_metadata(metrics: Dict, video_metrics: Dict, dirs: Dict[str, str], env_name: str):
    """Salva metadados em JSON"""
    
    # Combinar metricas
    full_metadata = {
        "environment": env_name,
        "algorithm": "PPO",
        "training": {
            "total_timesteps": metrics["total_timesteps"],
            "mean_reward": metrics["mean_reward"],
            "std_reward": metrics["std_reward"],
            "target_reward": metrics["target_reward"],
            "solved_reward": metrics["solved_reward"],
            "config": metrics["config"],
        },
        "demo_video": {
            "n_episodes": video_metrics["n_episodes"],
            "fps": video_metrics["fps"],
            "total_frames": video_metrics["total_frames"],
            "episode_rewards": video_metrics["episode_rewards"],
            "mean_reward": video_metrics["mean_reward"],
            "std_reward": video_metrics["std_reward"],
        },
        "timestamp": metrics["timestamp"],
        "model_path": metrics["model_path"],
        "video_path": video_metrics["video_path"],
    }
    
    if "vecnorm_path" in metrics:
        full_metadata["vecnorm_path"] = metrics["vecnorm_path"]
    
    # Salvar na pasta do baseline
    baseline_json = os.path.join(dirs["base"], f"{env_name}_ppo_baseline.json")
    with open(baseline_json, 'w') as f:
        json.dump(full_metadata, f, indent=2)
    print(f"\n  Metadata baseline: {baseline_json}")
    
    # Salvar metadata compativel com ECPG (na raiz)
    demo_metadata = {
        "environment": env_name,
        "algorithm": "PPO",
        "n_episodes": video_metrics["n_episodes"],
        "fps": video_metrics["fps"],
        "total_frames": video_metrics["total_frames"],
        "episode_rewards": video_metrics["episode_rewards"],
        "mean_reward": video_metrics["mean_reward"],
        "timestamp": video_metrics["timestamp"],
        "video_path": video_metrics["video_path"],
    }
    
    demo_json = f"{env_name}_demo_metadata.json"
    with open(demo_json, 'w') as f:
        json.dump(demo_metadata, f, indent=2)
    print(f"  Metadata demo: {demo_json}")
    
    return full_metadata


def generate_baseline(env_name: str, verbose: int = 1) -> Dict:
    """
    Pipeline completo: treina PPO, grava video, salva metricas
    
    Returns:
        full_metadata: Todas as metricas combinadas
    """
    print(f"\n{'#'*70}")
    print(f"# PPO BASELINE: {env_name}")
    print(f"{'#'*70}")
    
    # Criar diretorios
    dirs = create_output_dirs()
    
    # Treinar
    model, metrics, vecnorm_path = train_ppo(env_name, dirs, verbose)
    
    # Gravar video
    video_metrics = record_demo_video(model, env_name, dirs, vecnorm_path)
    
    # Salvar metadados
    full_metadata = save_metadata(metrics, video_metrics, dirs, env_name)
    
    print(f"\n{'='*70}")
    print(f"BASELINE COMPLETO: {env_name}")
    print(f"{'='*70}")
    print(f"  Mean Reward (treino): {metrics['mean_reward']:.2f}")
    print(f"  Mean Reward (demo): {video_metrics['mean_reward']:.2f}")
    print(f"  Video: {video_metrics['video_path']}")
    print(f"  Modelo: {metrics['model_path']}")
    
    return full_metadata


def main():
    parser = argparse.ArgumentParser(description="Gera baseline PPO para ambientes")
    parser.add_argument("--env", type=str, help="Nome do ambiente (ex: Reacher-v5)")
    parser.add_argument("--all", action="store_true", help="Gera para todos os ambientes")
    parser.add_argument("--verbose", type=int, default=1, help="Nivel de verbosidade")
    
    args = parser.parse_args()
    
    if args.all:
        envs = list(ENV_CONFIGS.keys())
    elif args.env:
        envs = [args.env]
    else:
        # Default: ambos os ambientes do teste
        envs = ["Reacher-v5", "LunarLander-v3"]
    
    results = {}
    
    print("\n" + "="*70)
    print("PPO BASELINE GENERATOR")
    print("="*70)
    print(f"Ambientes: {envs}")
    print("="*70)
    
    for env_name in envs:
        try:
            metadata = generate_baseline(env_name, args.verbose)
            results[env_name] = metadata
        except Exception as e:
            print(f"\nERRO em {env_name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Resumo final
    print("\n" + "#"*70)
    print("# RESUMO FINAL - PPO BASELINES")
    print("#"*70)
    
    for env_name, metadata in results.items():
        print(f"\n{env_name}:")
        print(f"  - Training Reward: {metadata['training']['mean_reward']:.2f}")
        print(f"  - Demo Reward: {metadata['demo_video']['mean_reward']:.2f}")
        print(f"  - Target: {metadata['training']['target_reward']}")
        print(f"  - Video: {metadata['video_path']}")
    
    print("\n" + "="*70)
    print("BASELINES PRONTOS PARA COMPARACAO COM ECPG!")
    print("="*70)


if __name__ == "__main__":
    main()
