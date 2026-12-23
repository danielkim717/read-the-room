#!/usr/bin/env bash
# 외부 사전학습 비교군: (1) 제3자 라벨로 학습된 SER (audeering wav2vec2, MSP-Podcast) zero-shot / linear probe
#                       (2) LLM zero-shot 자기보고·관찰자 평정 (El-Tawil et al. 2026 설정)
#   bash scripts/run_baselines.sh iemocap 0
set -euo pipefail
DS=${1:-all}; GPU=${2:-0}
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=$GPU
python -m rtr.run baseline-ser --dataset "$DS" --device cuda
python -m rtr.run baseline-llm --dataset "$DS" --exp stage3
