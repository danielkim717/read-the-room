#!/usr/bin/env bash
# Stage 3: 응답 생성 -> EPITOME 공감 점수 -> LLM 판정(루브릭) -> 사람 평가용 시트. 생성/판정 모델이 다르면 GPU 메모리를 단계별로 쓴다.
#   bash scripts/run_stage3.sh stage3 0,1,2,3
#   bash scripts/run_stage3.sh stage3 0 generate      (단계 하나만)
set -euo pipefail
EXP=${1:-stage3}; GPU=${2:-0}; STEP=${3:-}
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=$GPU
# EPITOME 분류기 (ER / IP / EX): 없을 때만 학습 (공개 Reddit 데이터, GPU 몇 분)
if [ -z "$STEP" ] || [ "$STEP" = "epitome" ]; then
  python -m rtr.run epitome-train --exp "$EXP" --device cuda
fi
if [ -n "$STEP" ]; then
  python -m rtr.run stage3 --exp "$EXP" --step "$STEP"
else
  python -m rtr.run stage3 --exp "$EXP"
fi
