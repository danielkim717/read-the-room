#!/usr/bin/env bash
# unit 표 생성 + 특징 추출 (GPU). 데이터셋별로 다른 GPU 에서 병렬 실행 가능.
#   bash scripts/prepare_data.sh iemocap 0          (데이터셋, GPU 번호)
#   bash scripts/prepare_data.sh werewolf 1 audio_text,face   (modalities 지정)
# K-EmoCon: 오디오 전처리(ASR / diarization / npz 특징)는 기존 `python -m rtr.cli` 명령으로 먼저 끝나 있어야 한다.
set -euo pipefail
DS=${1:?dataset}; GPU=${2:-0}; MODS=${3:-audio_text,face,rppg}
cd "$(dirname "$0")/.."
LOG=$(python -c "from rtr.config import work_root; print(work_root())")/logs
mkdir -p "$LOG"
export CUDA_VISIBLE_DEVICES=$GPU
python -m rtr.run prepare --dataset "$DS" 2>&1 | tee "$LOG/prepare_${DS}.log"
python -m rtr.run features --dataset "$DS" --modalities "$MODS" --device cuda 2>&1 | tee "$LOG/features_${DS}.log"
