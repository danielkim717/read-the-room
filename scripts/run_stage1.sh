#!/usr/bin/env bash
# Stage 1 실험. 이미 끝난 (dataset, method, seed) 는 건너뛴다 (중단 후 재실행 가능, --force 로 덮어쓰기).
#   bash scripts/run_stage1.sh stage1_main iemocap 0
#   bash scripts/run_stage1.sh stage1_ablation kemocon 1 "--method ours,no_orth --seed 0,1"
set -euo pipefail
EXP=${1:-stage1_main}; DS=${2:-all}; GPU=${3:-0}; EXTRA=${4:-}
cd "$(dirname "$0")/.."
LOG=$(python -c "from rtr.config import work_root; print(work_root())")/logs
mkdir -p "$LOG"
export CUDA_VISIBLE_DEVICES=$GPU
python -m rtr.run train --exp "$EXP" --dataset "$DS" $EXTRA 2>&1 | tee -a "$LOG/${EXP}_${DS}.log"
python -m rtr.run evaluate --exp "$EXP" --dataset "$DS" 2>&1 | tee "$LOG/${EXP}_${DS}_eval.log"
