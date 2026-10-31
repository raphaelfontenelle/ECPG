#!/bin/bash
#SBATCH --job-name=ppo_swim
#SBATCH --output=ppo_swim_%j.log
#SBATCH --error=ppo_swim_%j.err
#SBATCH --nodelist=lvci-06
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=4:00:00

echo "=============================================="
echo "PPO Swimmer-v5 Hyperparameter Test"
echo "Server: lvci-06"
echo "Started: $(date)"
echo "=============================================="

export HOME=/mnt/share/raphael
source /mnt/share/raphael/miniconda3/bin/activate
conda activate EUREKA
cd /mnt/share/raphael/EUREKA

export MUJOCO_GL=egl

echo "Testing config_4 (RL Zoo style - 1M steps)..."
python test_ppo_swimmer.py config_4

echo "=============================================="
echo "Finished: $(date)"
echo "=============================================="
