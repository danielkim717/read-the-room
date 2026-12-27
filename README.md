# Read the Room

내적 감정(본인 보고, **Hidden**)과 외적 감정(관찰자 지각, **Visible**)의 불일치를 추정한다. 그 결과를 불확실성으로 보정해 LLM 응답 경로를 나누는 연구 코드다 (IEEE Transactions on Affective Computing 투고 준비).

![framework](GenAI%20read%20the%20room.png)

| 단계 | 내용 | 코드 |
|---|---|---|
| Stage 1 | 2-stream (Text+Audio / Face+rPPG) Visible·Hidden 성분 분리, evidential Δ, 신뢰도 융합 | `src/rtr/stage1/` |
| Stage 2 | 불확실성 보정 Router (A: 일치, B: 불일치, NOISE: 신호 불량), conformal 임계값, 노이즈 강건성 | `src/rtr/router/` |
| Stage 3 | 이중 경로 LLM 공감 에이전트 (Path A Direct / Path B Intent-Aware Indirect), LLM 심사, 사람 평가 | `src/rtr/agents/` |

데이터셋은 K-EmoCon, IEMOCAP, Werewolf-XL, SENDv1(미수령)이다. 원본 데이터와 데이터에서 나온 결과는 EULA 때문에 레포에 넣지 않는다.

## 문서

- [docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md): 연구 질문, 비교군, 지표, ablation, 논문 표·그림 계획, 남은 일
- [docs/DATASETS.md](docs/DATASETS.md): 데이터셋별 라벨 정의와 확인한 이상점 (IEMOCAP 자기평가 척도 반전 등)
- [docs/SERVER.md](docs/SERVER.md): 서버 실행 순서
- [docs/BASELINES_AND_PROTOCOL.md](docs/BASELINES_AND_PROTOCOL.md): 비교군 목록과 Stage 1 학습·평가 프로토콜 (K-EmoCon, IEMOCAP)
- [docs/STAGE3.md](docs/STAGE3.md): LLM 에이전트 설계와 평가
- [docs/stage1_output_schema.json](docs/stage1_output_schema.json): Stage 2 → Stage 3 레코드 형식 (v0.2)
- `docs/data_check_<dataset>.md`: 데이터 점검 (`prepare`가 생성), [docs/results_stage1_v0.md](docs/results_stage1_v0.md): K-EmoCon T+A v0 결과

## 현재 상태

| 구성 요소 | 상태 |
|---|---|
| **현재 실험 대상** | **K-EmoCon, IEMOCAP** (본인·관찰자가 같은 VA 척도). `--dataset all` = 이 두 개 |
| 공통 unit 표 + 어댑터 (K-EmoCon, IEMOCAP, Werewolf-XL) | 완료. 실제 데이터로 검증 |
| SENDv1 | **현재 제외**. 데이터 수령 후 추가·설계 (초안 파서만 있음) |
| Werewolf-XL | **후순위**. 범주 자기보고 vs PAD 관찰자라 학습·평가 방식을 따로 설계한 뒤 진행 (hidden VA 구현 필요) |
| 미디어 특징 (WavLM, 텍스트 / ASR, 얼굴 표정, rPPG-POS) | 완료. 서버 GPU에서 실행 |
| Stage 1 제안 모델 + 비교군 (indep, joint, MISA, MulT, early fusion, SER, LLM zero-shot) | 완료. CPU smoke 통과 |
| Stage 2 Router + 노이즈 실험 | 완료. 합성 데이터에서 conformal 오경로 제어 확인 |
| Stage 3 에이전트 + LLM 심사 + 사람 평가 시트 | 완료. echo backend로 검증 |
| GPU 학습 / 실제 결과 | 서버에서 진행 |

## 설치와 확인

```bash
pip install -e ".[dev]"            # 로컬 (CPU)
bash scripts/setup_server.sh       # 서버 (GPU, conda, vLLM, ffmpeg)
cp configs/paths.example.yaml configs/paths.local.yaml   # 데이터 경로 지정 (git 제외)
python -m pytest -q                # 단위 테스트
python -m rtr.run smoke            # 합성 데이터 end-to-end (CPU, 약 1분)
```

## 실행

```bash
python -m rtr.run paths                                    # 경로 확인
python -m rtr.run prepare  --dataset all                   # unit 표 + docs/data_check_*.md
python -m rtr.run features --dataset iemocap               # 특징 (GPU)
python -m rtr.run train    --exp stage1_main --dataset iemocap
python -m rtr.run evaluate --exp stage1_main
python -m rtr.run baseline-ser --dataset iemocap           # 제3자 학습 SER 비교군
python -m rtr.run baseline-llm --dataset iemocap           # LLM zero-shot 비교군
python -m rtr.run router   --exp router                    # Stage 2 + 노이즈
python -m rtr.run stage3   --exp stage3                    # Stage 3
```

서버에서는 `scripts/*.sh`가 이 명령들을 GPU 지정, 로그와 함께 묶어 준다(`scripts/run_all.sh`: 전체 순서). 끝난 조합은 다시 실행할 때 건너뛴다.

K-EmoCon 오디오 전처리(ASR, diarization, 화자 매핑, 창 특징)는 기존 명령 `python -m rtr.cli extract | check | labels | audio16k | asr | diarize | mouth | speakermap | features`를 그대로 쓴다.

## 구조

```
configs/
  paths.example.yaml        데이터 위치 템플릿 (-> paths.local.yaml, git 제외)
  default.yaml, folds.yaml  K-EmoCon 전처리 / 쌍 단위 5-fold
  stage1.yaml               Stage 1 공통 하이퍼파라미터, 특징 인코더
  datasets/*.yaml           데이터셋별 척도, CV, 스트림 / modality, ASR, 텍스트 인코더
  experiments/*.yaml        stage1_main / ablation / delta / uncertainty, router, stage3
src/rtr/
  datasets/                 공통 unit 표 (base), 어댑터 4종, CV 분할, 합성 데이터
  features/                 feature store, 미디어 특징 (media), rPPG (POS), K-EmoCon npz 변환
  stage1/                   units (시퀀스, 마스크), model, losses, train (CV), evaluate
  baselines/                MISA / MulT / early fusion, 사전학습 SER, LLM zero-shot 평정
  router/                   router (점수, 게이트, conformal), noise (훼손 조건), records (스키마 v0.2), experiment
  agents/                   Stage 3 backend (vLLM / HF / echo), prompts, memory, pipeline, judge, human_eval
  experiments/              실험 설정 병합, 실행기, 특징 실행기, smoke
  run.py                    통합 CLI
  cli.py, data/, audio/, video/   K-EmoCon 전처리 (v0)
scripts/                    서버 실행 스크립트, SLURM 템플릿
tests/                      단위 테스트 (인과성, 라벨 파서 회귀, Router, 비교군, 에이전트)
```

## 설계 원칙

- **인과성**: 정규화(개인 running baseline), 시간 맥락, 맥락 modality, rPPG 창, Router 추세, Stage 3 메모리는 모두 과거와 현재만 본다. 테스트로 검사한다.
- **분할**: CV 그룹(토론 쌍 / 세션 / 화자) 단위로 나눈다. 학습 그룹 안의 inner-validation만 early stopping과 임계값에 쓴다.
- **동일 프로토콜**: 모든 비교군이 같은 unit, 특징, fold, 라벨, 지표를 쓴다.
- **라벨 척도**: VA를 [-1, 1]로 정규화하고 δ_norm 하나를 모든 데이터셋에 적용한다 (주 설정 0.5 = 1~5 척도의 1).
