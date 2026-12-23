#!/usr/bin/env bash
# 서버 최초 설정: conda 환경 + 패키지 설치 + 경로 설정 + 동작 확인
#   bash scripts/setup_server.sh            (환경 이름 기본값 rtr, CUDA 12.1 용 torch)
#   ENV=rtr CUDA=cu124 bash scripts/setup_server.sh
set -euo pipefail
ENV=${ENV:-rtr}
CUDA=${CUDA:-cu121}
cd "$(dirname "$0")/.."

if ! conda env list | grep -q "^${ENV} "; then
  conda create -y -n "$ENV" python=3.11
fi
eval "$(conda shell.bash hook)"
conda activate "$ENV"

pip install --upgrade pip
pip install torch torchvision torchaudio --index-url "https://download.pytorch.org/whl/${CUDA}"
pip install -e ".[server,dev]"

command -v ffmpeg >/dev/null || conda install -y -c conda-forge ffmpeg

if [ ! -f configs/paths.local.yaml ]; then
  cp configs/paths.example.yaml configs/paths.local.yaml
  echo ">> configs/paths.local.yaml 을 만들었습니다. 데이터 경로를 서버에 맞게 고치세요."
fi

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count(), 'GPUs')"
python -m rtr.run paths
python -m pytest -q
python -m rtr.run smoke
