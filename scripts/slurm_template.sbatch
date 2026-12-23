#!/usr/bin/env bash
# SLURM 클러스터용 예시: sbatch --export=EXP=stage1_main,DS=iemocap scripts/slurm_template.sbatch
#SBATCH --job-name=rtr
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
eval "$(conda shell.bash hook)"; conda activate rtr
cd "$SLURM_SUBMIT_DIR"
python -m rtr.run train --exp "${EXP:-stage1_main}" --dataset "${DS:-all}"
python -m rtr.run evaluate --exp "${EXP:-stage1_main}" --dataset "${DS:-all}"
