#!/usr/bin/env bash
# Stage 2: stage1_main 예측을 라우팅 + 노이즈 조건 평가 (저장된 fold 모델을 다시 불러옴)
#   bash scripts/run_router.sh router 0
set -euo pipefail
EXP=${1:-router}; GPU=${2:-0}
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=$GPU
python -m rtr.run router --exp "$EXP"
