#!/bin/bash
#SBATCH --job-name=ecpg
#SBATCH --gpus=1
#SBATCH --nodelist=<cluster-node>
#SBATCH --output=ecpg_%j.log
#SBATCH --error=ecpg_%j.err

# Activate the conda environment (adjust to your installation)
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ecpg
export MUJOCO_GL=egl

# Run from the repository root
cd "$(dirname "$0")/.."

echo -e "7\n5" | python src/main.py
