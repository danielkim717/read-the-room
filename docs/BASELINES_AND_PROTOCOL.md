# 비교군과 학습·평가 프로토콜 (Stage 1)

Stage 1에서 무엇과 비교하고 어떤 절차로 학습·평가하는지 정리한 문서다. 내용은 코드와 설정 파일 기준이며, 숫자를 바꾸려면 아래에 적은 설정 파일을 고친다.
- 연구 질문, Router, Stage 3: [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md), [STAGE3.md](STAGE3.md)
- 서버 실행: [SERVER.md](SERVER.md)

## 1. 범위

- **대상 데이터셋**: K-EmoCon, IEMOCAP. 두 데이터셋은 본인(hidden)과 관찰자(visible)가 같은 VA 척도로 평가했다.
  - Werewolf-XL: 학습·평가 방식을 따로 설계한 뒤 진행한다(후순위, `datasets/werewolf.py` 머리말).
  - SENDv1: 데이터를 받은 뒤 추가한다.
- **과제**: unit마다 다음을 예측한다.
  1. visible VA
  2. hidden VA
  3. Δ = hidden − visible
  4. 불일치 여부 I = |Δ| ≥ δ (valence, arousal 각각)
- **범주형 감정 분류는 현재 과제에 없다.** K-EmoCon의 5가지 감정 강도는 보조 회귀 헤드로만 쓴다.

## 2. 데이터와 라벨

| | K-EmoCon | IEMOCAP |
|---|---|---|
| 평가 단위 (unit) | 5초 창 × 참가자 (4,036개) | 발화 (10,039개) |
| visible | 외부 평가자 5명 평균 (1~5) | 외부 평가자 평균 (대부분 2명, 1~5) |
| hidden | 본인 사후 평정 (1~5, 모든 unit) | 배우 본인 평정 (1~5): 즉흥 대화의 2,410개 발화만, Session 4에는 없음 |
| 상대 정보 | 토론 상대가 본 이 참가자의 VA (분석용) | – |
| 시퀀스 (시간 순서 단위) | 참가자 세션 (32개) | 대화 × 화자 (302개) |
| 교차검증 | 토론 쌍 단위 고정 5-fold (`configs/folds.yaml`) | 세션 단위 5-fold = leave-one-session-out |
| 검증용 그룹 (early stopping, 임계값) | 학습 쌍 중 2쌍 | 학습 세션 중 1세션 (hidden이 있는 세션에서 고름) |
| 본인–관찰자 CCC (V / A) | 0.047 / 0.048 | 0.778 / 0.571 |
| I 비율 (δ_norm 0.5, V / A) | 0.279 / 0.420 | 0.257 / 0.302 |

- **척도 변환**: VA를 [-1, 1]로 바꾼다((x − 3) / 2). 주 설정은 δ_norm = 0.5이며, 원래 1~5 척도의 δ = 1과 같다.
- **IEMOCAP 자기평가 파일 주의**: `Self-evaluation/*_atr.txt`는 valence와 activation이 뒤집혀 있어 읽지 않는다. 본문 평가 파일의 해당 행을 쓴다(`docs/DATASETS.md`).
- **결측 처리**: 라벨이 없는 unit(IEMOCAP의 대본 대화, Session 4)도 visible 학습에는 쓴다. 손실과 지표는 원소 단위 마스크로 관측된 값만 계산한다.

## 3. 입력 특징 (모든 방법이 같은 입력을 쓴다)

| stream | modality | 추출 | K-EmoCon | IEMOCAP |
|---|---|---|---|---|
| s1 | audio | WavLM-base-plus, 6~12층 평균의 시간축 평균‖표준편차 (1,536차원) | 본인 발화 구간 (화자 분리) | 발화 wav |
| s1 | text | `j-hartmann/emotion-english-distilroberta-base` (pooled 표현‖감정 logits) | 본인 발화 ASR (Whisper) | 공식 전사 |
| s1 맥락 | partner / 대화 맥락 | 같은 인코더 | 상대 음성·텍스트 (`audio_p`, `text_p`) | 직전 상대 발화 텍스트 (`text_ctx`) |
| s2 | face | `trpakov/vit-face-expression`, 5 fps, 최대 16프레임 | 정면 영상 (32명 중 21명) | 분할 화면에서 해당 배우 쪽 |
| s2 | rPPG | POS, 과거 15초 창 | 정면 영상 | 분할 화면에서 해당 배우 쪽 |
| – | quality | 발화 유무·길이, 단어 수, ASR 신뢰도, 얼굴 검출률, rPPG SNR 등 | ✔ | ✔ |

- 특징은 시퀀스마다 **과거 통계로만 정규화**한다(개인 running baseline). 학습 fold 전체의 평균·분산을 prior로 두고 줄여 가는 방식이다(`norm_prior_n: 10`).
- 없는 modality는 0으로 채우고 존재 여부 mask를 함께 준다.

## 4. 제안 모델 (`ours`, 요약)

세부 구조는 `src/rtr/stage1/model.py`에 있다.

- **stream별 인코더**: modality 투영 → 현재 unit, 과거 6개 unit의 GRU 요약, 과거 EMA 상태를 결합한다. 시간 맥락은 모두 과거만 본다.
- **성분 분리**: z_vis와 z_hid로 나누고 직교 손실과 복원 손실을 준다.
- **출력 헤드**:
  - visible 헤드: z_vis → visible VA
  - hidden 헤드: z_hid → Δ. Normal-Inverse-Gamma 분포(evidential)로 내므로 불확실성 σ가 함께 나온다.
  - hidden VA = visible VA + Δ̂
- **Cross-modal residual**: 다른 stream의 표현을 z_hid에 더한다.
- **stream 융합**: 가중치 w ∝ 신뢰도 u / σ²로 합친다.

## 5. 비교군

모든 비교군은 **같은 unit, 특징(맥락 포함), fold, 정규화, 라벨 마스크, 지표**를 쓴다. 학습형 비교군은 같은 seed 5개로 돌린다.

### 5.1 학습 구조 비교 (인코더는 ours와 같고 출력 방식만 다름)

ours와 같은 인코더(시간 맥락, 개인 정규화 포함)를 쓰고 헤드와 학습 목표만 바꾼다. 따라서 성분 분리와 Δ 직접 학습의 효과만 따로 볼 수 있다.

| 이름 | 학습 방식 | Δ̂ | 검증하는 것 |
|---|---|---|---|
| `direct_vis` | visible VA 하나만 회귀 | – | (아래 파생 방법의 재료) |
| `direct_hid` | hidden VA 하나만 회귀 | – | (아래 파생 방법의 재료) |
| **indep** (파생) | direct_vis + direct_hid | hid − vis | 두 모델을 따로 학습해 빼는 것으로 충분한가 |
| **observer_to_self** (파생) | direct_vis 예측을 본인 감정으로 그대로 씀 | 0 | 관찰자 라벨로 학습한 모델이 자기보고를 대신할 수 있는가 (El-Tawil et al. 2026의 주 설정) |
| **self_neutral** (파생) | visible = 0(중립) 고정, hidden은 direct_hid | hid | 자명 기준선 |
| **const** (파생) | 학습 fold 라벨 평균 | 평균 Δ | 자명 기준선 |
| **joint** | 한 인코더 + visible·hidden 두 헤드 동시 학습 | hid − vis | 본인·관찰자 공동 모델링 (Zhang, Essl & Mower Provost, ICMI 2016) |

### 5.2 기존 다중모달 모델 (인코더가 다름, joint 방식으로 visible·hidden 동시 예측)

| 이름 | 구조 | 원 논문과 다른 점 | 검증하는 것 |
|---|---|---|---|
| **MISA** | modality별 공통(invariant) / 고유(specific) 부분공간, 유사도(CMD) · 차이(직교) · 복원 손실 (가중치 1.0 / 0.3 / 1.0), Transformer 융합 | 융합 벡터 뒤에 GRU를 붙였다. 과거만 보게 해서 ours와 시간 맥락을 맞췄다 (`temporal: false`면 원형) | "성분 분리"의 대표 기존 방법과 비교 (Hazarika et al., ACM MM 2020) |
| **MulT** | modality 쌍별 cross-modal attention + modality별 self-attention Transformer (4 heads, 1층) | **과거만 보는 attention mask** 적용 (원형은 양방향) | 강한 다중모달 융합 (Tsai et al., ACL 2019) |
| **early_fusion** | modality 연결 + quality → 2층 MLP, 시간 맥락 없음 | – | 시간 맥락의 효과 |

### 5.3 외부 사전학습 모델 (Stage 1 학습 없음)

| 이름 | 내용 | 대상 unit |
|---|---|---|
| **ser_zeroshot** | `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` (MSP-Podcast 관찰자 라벨로 학습)의 V/A 출력을 visible과 hidden 양쪽에 사용 (Δ̂ = 0) | 본인 음성이 있는 unit (K-EmoCon은 화자 분리로 본인 구간만 남김) |
| **ser_linear** | 위 SER 출력 3개 + 시퀀스 내 과거 평균 → fold마다 Ridge(α = 1)로 visible·hidden 회귀. 같은 fold 사용 | 같음 |
| **llm_zeroshot** | LLM(Qwen3-8B, temperature 0)이 전사와 직전 4개 turn을 보고 (a) 본인이 보고할 감정과 (b) 관찰자가 볼 감정을 1~5로 평정 | 전사가 있는 unit. 학습이 없으므로 `fold=all` 하나로 기록 |

외부 비교군의 예측은 `results/baselines/`에 저장되고, `evaluate`가 같은 표에 넣는다(`stage1_main.yaml: external_baselines`). 단, 학습형 방법은 fold마다 검증 데이터로 불일치 임계값(F1용)을 정하지만, ser_zeroshot과 llm_zeroshot에는 검증 데이터가 없어 중앙값을 쓴다. AUROC와 AUPRC는 임계값과 무관하므로 직접 비교할 수 있다.

### 5.4 불확실성 추정 비교 (Router 입력, `stage1_uncertainty`)

| 이름 | 방식 |
|---|---|
| `ours` | evidential (NIG) |
| `ours_gauss` | Gaussian NLL (평균 + 분산 출력) |
| `ours_none` | MSE (불확실성 없음) |
| MC dropout | 위 모델들에서 dropout 20회 샘플의 표준편차 (`mc_samples: 20`) |
| deep ensemble (`*_ens`) | seed 5개 예측의 평균과 표준편차 (평가 단계에서 자동 생성) |

## 6. 학습 프로토콜

| 항목 | 값 | 설정 위치 |
|---|---|---|
| 분할 | CV 그룹 단위 (쌍 / 세션). 시험 그룹은 학습 중 어떤 결정에도 쓰지 않음 | `configs/datasets/*.yaml: cv` |
| 검증 | 학습 그룹에서 뗀 검증 그룹. early stopping과 불일치 임계값에만 사용 | `inner_val_groups` |
| 분할 seed | 42 (모든 방법·seed가 같은 fold를 씀) | `train.split_seed` |
| 배치 | 시퀀스 8개 (시퀀스 전체를 한 번에 넣음) | `train.batch_seqs` |
| 최적화 | AdamW, lr 1e-3, weight decay 1e-3, gradient clip 5.0 | `train` |
| epoch | 최대 150, patience 20 (검증 점수가 20 epoch 동안 나아지지 않으면 멈추고 최고 시점으로 되돌림) | `train.epochs / patience` |
| 검증 점수 | 검증 그룹의 MSE (visible VA + hidden VA; direct는 해당 라벨만) | `losses.selection_score` |
| 출력 초기화 | 헤드 bias를 학습 fold 라벨 평균으로 (ours의 Δ 헤드는 hidden 평균 − visible 평균) | `init_bias` |
| 불일치 unit 가중 | hidden / Δ 손실에서 I = 1인 unit에 가중치 2 | `train.pos_weight` |
| modality dropout | 학습 중 시퀀스 단위로 s2(얼굴+rPPG)를 30% 확률로 끔 (영상 결측에 대비) | `train.modality_dropout` |
| VA 손실 | MSE (ablation에서 MSE + CCC) | `train.va_loss` |
| ours 추가 손실 | 직교 0.1, 복원 0.1, evidential 정규화 0.01, 신뢰도 BCE 0.1 (오차 < 0.25면 신뢰) | `train.lambda_*`, `rel_err_thr` |
| 보조 감정 헤드 | K-EmoCon 5가지 감정 강도, 가중 0.5 | `train.lambda_emo` |
| 모델 크기 | 투영 64, 은닉 128, z 64, dropout 0.5 | `model` |
| seed | 주 실험 5개 (0~4), ablation과 δ 민감도 3개 | `configs/experiments/*.yaml` |

## 7. 평가 프로토콜

- **집계 방식**: fold별 시험 예측을 모두 모아 한 번에 지표를 계산한다. 시험 unit은 정확히 한 번씩만 예측된다. seed별로 계산한 뒤 평균 ± 표준편차로 보고한다.
- **지표** (`stage1/evaluate.py`):
  - visible / hidden CCC와 MAE (V, A)
  - Δ CCC
  - 불일치 탐지:
    - AUROC, AUPRC: 점수 = |Δ̂| − σ, σ가 없으면 |Δ̂|. σ를 빼지 않은 AUROC도 따로 기록한다.
    - F1: 임계값은 fold별 검증 그룹에서 F1이 최대가 되도록 정한다.
  - **참가자 내 AUROC**: 참가자마다 AUROC를 구해 평균한다. 사람 간 수준 차이를 뺀 판별력이다.
- **95% 신뢰구간**: CV 그룹(쌍 / 세션) 단위 bootstrap 1,000회 (hidden CCC, I AUPRC).
- **부분집합**:
  - 전체
  - 말하는 중 / 듣는 중: K-EmoCon. 본인 발화가 있는 창인지로 나눈다.
- **개인 보정** (`calib_k: [0, 5, 10]`): 각 시험 시퀀스의 처음 k개 자기보고로 Δ̂의 평균 오차를 보정한다. 과거 라벨만 쓰므로 인과적이다. 보정에 쓴 unit은 평가에서 뺀다.
- **δ 다시 계산**: 저장된 예측에 실험의 δ로 라벨을 다시 붙여 평가하므로, 한 번 학습한 모델로 여러 δ를 볼 수 있다. 다만 `stage1_delta`는 학습 가중치(pos_weight)도 δ에 따라 달라지므로 δ마다 다시 학습한다.
- **산출물**:
  - `results/<실험>/<데이터셋>/<tag>/summary.md`: 표
  - `metrics.json`
  - `results/<실험>/metrics_long.csv`: 모든 seed · 부분집합 · 지표, 긴 형식

## 8. 실험 묶음과 실행 규모

| 실험 | 방법 | seed | 학습 실행 수 (2개 데이터셋) |
|---|---|---|---|
| `stage1_main` | ours, direct_vis, direct_hid, joint, misa, mult, early_fusion (+ 파생 4개, 외부 3개) | 5 | 7 × 5 × 2 = 70 (실행마다 5 fold) |
| `stage1_ablation` | ours + ablation 15종 | 3 | 16 × 3 × 2 = 96 |
| `stage1_delta` | ours, direct_vis, direct_hid, joint × δ 3개 | 3 | 4 × 3 × 3 × 2 = 72 |
| `stage1_uncertainty` | ours, ours_gauss, ours_none (+ MC dropout, ensemble) | 5 | 3 × 5 × 2 = 30 |

끝난 실행(`predictions.csv`가 있는 것)은 다시 실행할 때 건너뛴다(`--force`로 강제).

```bash
bash scripts/run_stage1.sh stage1_main kemocon 0
bash scripts/run_stage1.sh stage1_main iemocap 1
bash scripts/run_baselines.sh kemocon 0        # ser_zeroshot, ser_linear, llm_zeroshot
bash scripts/run_baselines.sh iemocap 1
python -m rtr.run evaluate --exp stage1_main   # 모든 방법을 한 표로
```

## 9. 알려진 한계와 결정이 필요한 점

1. **본인·관찰자 척도 차이 (K-EmoCon)**: 관찰자 라벨은 평가자 평균이라 중립 쪽으로 압축되어 있다(표준편차 0.11 / 0.20 vs 본인 0.42 / 0.50). 참가자별 평균 차이가 Δ arousal 분산의 36%를 설명한다. 지금의 Δ에는 "감정 숨김"과 "척도 사용 습관"이 섞여 있다. 개인 보정(`calib_k`)이 일부를 다루지만, 참가자 평균을 뺀 Δ를 민감도 분석으로 넣을지는 아직 정하지 않았다.
2. **IEMOCAP hidden의 의미**: 배우의 자기평가는 실제로 느낀 감정이라기보다 연기하려던 감정에 가깝다. 또 즉흥 대화에만 있다. 논문에 한계로 적는다.
3. **K-EmoCon 화자 매핑**: 3쌍(p11·p12, p17·p18, p27·p28)이 생리신호로 임시 매핑되어 있다. p11·p12는 신뢰 점수가 0.04다. 녹음을 들어 보고 `configs/speaker_map_manual.csv`에 적으면 이 수동 매핑이 가장 먼저 반영된다.
4. **영상 결측**: K-EmoCon은 32명 중 21명만 영상이 있다. 나머지는 s2 없이 학습·평가된다(modality dropout으로 대비).
5. **범주형 분류 비교군 없음**: IEMOCAP 범주 라벨(visible 10,039 / hidden 2,409)로 범주 과제를 추가할지 정해야 한다.
6. **실제 데이터 실행 범위**: 학습형 비교군은 K-EmoCon 텍스트+음성으로 CPU에서 짧게 학습·평가까지만 확인했다. IEMOCAP 학습, 얼굴·rPPG·WavLM 추출, SER, LLM 평정은 서버에서 처음 실행된다.
