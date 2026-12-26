#!/usr/bin/env bash
# 전체 순서 (GPU 4장 기준 예시). 각 단계는 재실행해도 끝난 부분을 건너뛴다.
set -euo pipefail
# 현재 대상: K-EmoCon, IEMOCAP (본인·관찰자 같은 척도). Werewolf-XL은 별도 설계 후, SENDv1은 수령 후 추가.
cd "$(dirname "$0")/.."
# 1) 데이터 준비 + 특징 (데이터셋별 GPU 병렬)
bash scripts/prepare_data.sh kemocon 0 audio_text,face,rppg &
bash scripts/prepare_data.sh iemocap 1 &
wait
# 2) Stage 1 주 실험 (데이터셋별 GPU 병렬)
bash scripts/run_stage1.sh stage1_main kemocon 0 &
bash scripts/run_stage1.sh stage1_main iemocap 1 &
wait
# 3) 외부 비교군
bash scripts/run_baselines.sh iemocap 0 &
bash scripts/run_baselines.sh kemocon 1 &
wait
# 4) ablation / δ / 불확실성
bash scripts/run_stage1.sh stage1_ablation all 0 &
bash scripts/run_stage1.sh stage1_delta all 1 &
bash scripts/run_stage1.sh stage1_uncertainty all 2 &
wait
# 5) Router + 노이즈, 6) Stage 3
bash scripts/run_router.sh router 0
bash scripts/run_stage3.sh stage3 0,1,2,3
