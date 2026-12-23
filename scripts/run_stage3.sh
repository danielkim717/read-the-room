#!/usr/bin/env bash
# Stage 3: 응답 생성 -> LLM 판정 -> 사람 평가용 시트. 생성/판정 모델이 다르면 GPU 메모리를 단계별로 쓴다.
#   bash scripts/run_stage3.sh stage3 0,1,2,3
#   bash scripts/run_stage3.sh stage3 0 generate      (단계 하나만)
set -euo pipefail
EXP=${1:-stage3}; GPU=${2:-0}; STEP=${3:-}
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=$GPU
if [ -n "$STEP" ]; then
  python -m rtr.run stage3 --exp "$EXP" --step "$STEP"
else
  python -m rtr.run stage3 --exp "$EXP"
fi
