# Read the Room

Visible / Hidden 감정 불일치(incongruence) 판정과, 그 결과를 이용한 LLM 응답 분기를 다루는 연구 코드.
데이터셋은 K-EmoCon을 사용한다. 원본 데이터는 EULA 때문에 레포에 포함하지 않는다.

- **1단계**: Visible 감정(외부 관찰자 라벨)과 Hidden 감정(본인 라벨)을 추정하고, 일치 / 불일치 / 신호 품질 문제를 판정한다.
- **2단계**: 1단계 출력([docs/stage1_output_schema.json](docs/stage1_output_schema.json))으로 분기를 정하고 LLM 응답을 생성한다.

## 현재 구현 범위

| 구성 요소 | 상태 |
|---|---|
| 데이터 점검, 라벨 정의 (Δ = self − external mean, I_val / I_aro) | 완료 |
| 오디오: 16kHz 변환, ASR(faster-whisper), VAD, 2화자 diarization | 완료 |
| 화자 → 참가자 매핑 | **임시** (생리신호 상관 기반). 영상 기반 방식은 영상 도착 후 구현 |
| Text / Audio 특징 (WavLM, emotion-DistilRoBERTa, 고정 인코더) | 완료 |
| Stream 1(T+A): Visible/Hidden 분리 모델, evidential Δ, 직교·복원 손실 | 완료 |
| 쌍 단위 그룹 CV, 비교 기준선 (indep / joint / observer→self / 자명 기준선) | 완료 |
| Stream 2(Face + rPPG), 신뢰도 융합 | 구조만 있음. 영상 도착 후 특징 추가 |
| Router (품질 게이트, 분기), 노이즈 평가 | 다음 단계 |

## 설치

```bash
pip install -e .[dev]
```

`configs/default.yaml`의 `paths.raw_dir`(원본 tar.gz 위치)와 `paths.work_dir`(산출물 위치)를 로컬 환경에 맞게 고친다.

## 실행 순서

```bash
python -m rtr.cli extract      # tar.gz 압축 해제 -> work_dir/raw
python -m rtr.cli check        # 데이터 점검 리포트 -> docs/data_check.md
python -m rtr.cli labels       # 5초 창 라벨 테이블
python -m rtr.cli audio16k     # 16 kHz mono 변환
python -m rtr.cli asr          # 전사 + 단어 타임스탬프 + VAD
python -m rtr.cli diarize      # 2화자 diarization
python -m rtr.cli speakermap   # spk0/spk1 -> 참가자 (configs/speaker_map_manual.csv로 수동 지정 가능)
python -m rtr.cli features     # 창 x 화자 단위 특징
python -m rtr.cli train        # 제안 모델 (5-fold 쌍 단위 CV)
python -m rtr.cli baselines    # direct_vis, direct_hid, joint
python -m rtr.cli evaluate     # runs/metrics.json, runs/summary.md
python -m rtr.cli export       # 2단계 입력 JSONL
```

## 구조

```
configs/            default.yaml (경로, 하이퍼파라미터), folds.yaml (쌍 단위 5-fold), speaker_map_manual.csv
docs/               data_check.md, stage1_output_schema.json
src/rtr/
  data/             압축 해제, 라벨 테이블, 데이터 점검
  audio/            16k 변환, ASR + VAD, diarization, 화자 매핑
  features/         WavLM / 텍스트 인코더 특징 (창 x 화자)
  stage1/           dataset (인과적 정규화), model, losses, train (CV), evaluate, infer (출력 형식)
  utils/metrics.py  CCC, macro-F1(3단계), AUROC / AUPRC, 쌍 단위 bootstrap
tests/              단위 테스트 (인과성 검사 포함)
```

## 설계 원칙

- **인과성**: 특징 정규화(누적 평균·분산 + 학습 fold 전역 prior), Mid window(과거 30초), EMA 누적 상태는 모두 현재 시점 이전 창만 사용한다. 이 성질은 `tests/test_core.py`가 검사한다.
- **분할**: 토론 쌍 단위로 나눈다. 학습 fold 안에서 검증용 쌍 2개를 따로 떼어 early stopping과 임계값 결정에 쓴다.
- **동일 프로토콜**: 비교 모델도 같은 분할, 같은 라벨, 같은 특징, 같은 지표로 학습하고 평가한다.
