# 실험 설계 (IEEE TAFFC 투고용)

작업 제목: *Beyond the Mask: Component-Disentangled Incongruence Routing & Intent-Aware Empathy* (`GenAI read the room.png`)

내적 감정(본인 보고, Hidden)과 외적 감정(관찰자 지각, Visible)이 어긋날 때를 탐지한다. 그 신뢰도에 따라 LLM 응답 경로를 나누는 피드백 루프를 만들고 평가한다.

## 1. 연구 질문과 가설

| RQ | 질문 | 가설 | 주 실험 |
|---|---|---|---|
| RQ1 | Visible / Hidden 성분 분리 모델이 불일치(Δ)를 기존 방식보다 잘 추정하는가? | 분리 + Δ 직접 학습 > 독립 모델 차이 (indep), joint, observer→self | `stage1_main` |
| RQ2 | 어떤 신호가 hidden 성분에 기여하는가? | valence는 텍스트, arousal은 생리(rPPG) / 음성이 주로 담당한다 (El-Tawil et al.: 자기보고 activation은 관찰 단서로 예측이 어렵다) | `stage1_ablation` (stream / modality 제거) |
| RQ3 | 불확실성으로 보정한 Router가 노이즈 상황에서 잘못된 Path B(오경로)를 줄이는가? | evidential σ + 신뢰도 게이트 + conformal 임계값이 오경로율을 α 근처로 유지한다 | `router` |
| RQ4 | 라우팅된 이중 경로 LLM 응답이 공감, 비침습성, 자기개방 유도에서 더 나은가? | routed > vanilla / visible_only / direct_hidden. 특히 direct_hidden보다 비침습성이 높다 | `stage3` |
| RQ5 | 개인 baseline(인과적 정규화, 소량 자기보고 보정)이 사람 간 차이를 줄이는가? | 분산의 15~35%가 사람 간 차이(K-EmoCon v0 진단)이므로 보정하면 Δ 지표가 오른다 | `calib_k`, `no_causal_norm` |

## 2. 데이터셋 역할

| 데이터셋 | 맥락 | RQ1 | RQ2 | RQ3 | RQ4 | 비고 |
|---|---|---|---|---|---|---|
| K-EmoCon | 자연스러운 토론 (한국인, 영어) | ✔ | ✔ (영상 21명, E4/Polar 생리 정답) | ✔ | ✔ | 자기보고와 관찰자의 일치도가 매우 낮다 (CCC ≈ 0.05) |
| IEMOCAP | 연기 대화 | ✔ (2,410 turn) | ✔ | ✔ | ✔ | 일치도가 높다 (CCC 0.78 / 0.57) → 대비되는 조건 |
| Werewolf-XL | 속임수 게임 (중국어, 9인) | – | – | – | – | **후순위**. 본인 범주 vs 관찰자 PAD라 학습·평가 방식을 따로 설계한 뒤 진행. 속임수 맥락이라 masking 분석에 가치가 크다 |
| SENDv1 | 개인 서사 독백 | – | – | – | – | **현재 제외**. 수령 후 추가·설계 |

두 데이터셋의 일치도가 정반대다(K-EmoCon ≈ 0, IEMOCAP 0.78). 논문에서는 "자기보고와 관찰자의 정렬 정도에 따라 성분 분리 효과가 어떻게 달라지는가"를 하나의 분석 축으로 쓸 수 있다.

## 3. 공통 프로토콜

- **라벨**: VA를 [-1, 1]로 정규화하고, Δ = hidden − visible로 둔다. 불일치는 I = |Δ| ≥ δ_norm이며 주 설정은 δ_norm = 0.5다. 민감도 분석은 0.25 / 0.5 / 0.75로 한다(`stage1_delta`).
- **분할**: CV 그룹 단위로 나눈다(쌍 / 세션 / 화자). 학습 그룹 안에서 inner-validation 그룹을 떼어 early stopping과 Router 임계값에만 쓴다. 시험 그룹은 학습 중 어떤 결정에도 쓰지 않는다.
- **인과성**:
  - 특징 정규화(개인 running baseline), Mid-term GRU, EMA, 맥락 modality, rPPG 창은 모두 현재 시점까지만 본다.
  - Router의 추세 단서와 Stage 3 메모리도 과거만 본다.
  - 이 조건은 테스트로 검사한다(`tests/`).
- **동일 조건**: 모든 비교군이 같은 unit, 특징, fold, 라벨, 지표를 쓴다.
- **반복**: 5 seeds. 표에는 평균 ± 표준편차를 쓰고, 95% CI는 그룹 단위 bootstrap(1,000회)으로 구한다.

## 4. 방법과 비교군

세부 구조, 학습 설정, 평가 절차는 [BASELINES_AND_PROTOCOL.md](BASELINES_AND_PROTOCOL.md)에 정리했다.

| 이름 | 설명 | 근거 / 검증하는 것 |
|---|---|---|
| **ours** | 2-stream (Text+Audio / Face+rPPG) 성분 분리, evidential Δ, 신뢰도 융합, cross-modal residual, 인과적 시간 맥락 | 제안 |
| indep | visible 모델과 hidden 모델을 따로 학습하고 Δ̂ = 차이 | "두 모델의 차이"로 충분한가 |
| observer_to_self | 관찰자 라벨로 학습한 모델을 자기보고에 그대로 적용 (Δ̂ = 0) | El-Tawil et al. 2026의 주 설정 |
| self_neutral | visible = 중립 고정 | 자명 기준선 |
| const | 학습 fold 평균 | 자명 기준선 |
| joint | 한 인코더 + 두 헤드 (self / observer joint modeling) | Zhang, Essl & Mower Provost, ICMI 2016 |
| MISA | modality-invariant / -specific 부분공간 분리 (인과적 GRU 추가) | Hazarika et al., ACM MM 2020: "성분 분리"의 대표 기존 방법 |
| MulT | 인과적 cross-modal transformer | Tsai et al., ACL 2019: 강한 다중모달 융합 |
| early_fusion | 시간 맥락 없는 MLP | 시간 맥락의 효과 |
| ser_zeroshot / ser_linear | MSP-Podcast로 학습한 wav2vec2 SER (audeering) zero-shot / fold별 linear probe | Wagner et al., TPAMI 2023. 제3자 학습 모델의 전이 (El-Tawil et al.) |
| llm_zeroshot | LLM이 전사로 본인 감정과 관찰자 지각을 평정 | El-Tawil et al. 2026 (gpt-oss, Qwen3 zero-shot) |
| ours_ens / MC dropout / gaussian | 불확실성 추정 방식 비교 | Router 입력의 질 |

## 5. 지표

- **Stage 1**:
  - visible / hidden CCC (V, A)와 Δ CCC
  - 불일치 탐지 AUROC / AUPRC(점수 = |Δ̂| − σ)와 F1(임계값은 inner-val에서 결정)
  - **참가자 내 AUROC**: 사람 간 수준 차이를 뺀 판별력
  - 부분집합별 결과: 말하는 중 / 듣는 중(K-EmoCon, Werewolf-XL), 첫 30초 전후
- **개인 보정**: 각 시험 시퀀스의 첫 k개(5, 10) 자기보고로 Δ̂ 편향을 보정한다. 보정에 쓴 unit은 평가에서 뺀다.
- **Router**:
  - 경로 정확도, balanced accuracy
  - **오경로율**(일치인데 Path B로 보낸 비율)과 Path B 재현율
  - coverage(NOISE가 아닌 비율), risk-coverage 곡선의 AURC, route_prob의 ECE
- **Stage 3**:
  - LLM-judge 1~5점: 공감(EPITOME 기반), hidden 상태 적합도, 비침습성, 자기개방 유도, 안전성, 종합
  - pairwise 승률(제시 순서를 바꿔 두 번 평가)
  - 자동 지표: 길이, distinct-2, 숨긴 감정을 직접 지적한 비율
  - 사람 평가: 블라인드 시트, Krippendorff α

## 6. Ablation (`stage1_ablation`)

| 이름 | 제거하는 것 |
|---|---|
| no_orth / no_recon / no_disentangle | 직교 손실 / 복원 손실 / 둘 다 |
| no_evidential, gaussian_unc | NIG 대신 MSE / Gaussian NLL |
| no_temporal | Mid-term GRU와 EMA |
| no_causal_norm | 개인 running baseline (fold 전역 z-score로 대체) |
| no_context | partner / 대화 맥락 modality |
| no_xres | cross-modal residual link |
| s1_only / s2_only | stream 하나만 사용 |
| no_text / no_audio / no_rppg | modality 하나 제거 |
| ccc_loss | MSE + CCC 손실 |

## 7. Router와 노이즈 연구 (`router`)

- 점수 3종: `lcb` = max(|Δ̂| − σ), `raw` = max|Δ̂|, `figure` = ‖Δ̂‖·Π u_s(그림 수식)
- 게이트 4종: none / reliability / sigma / both
- 임계값 규칙 2종:
  - conformal(오경로 상한 α = 0.1)
  - F1 최대화
- 노이즈 조건 12종:
  - stream 결측, modality 결측
  - 얼굴의 무작위 50% 결측
  - 오디오 특징 잡음(1σ, 2σ), rPPG 잡음
  - unit 30% 결측
  - 복합 조건
- 임계값은 **깨끗한 검증 데이터**에서만 정하고, 훼손된 시험 데이터에 적용한다. 배포 상황을 흉내 내기 위해서다.
- 합성 데이터 확인 결과(smoke): conformal 규칙은 오경로율을 α = 0.1 근처(0.07~0.13)로 유지했다. F1 규칙은 0.7을 넘었다. Stream 2가 빠지면 제안 모델은 σ가 커지면서 Path B를 거의 내지 않았다(보수적 fallback).

## 8. Stage 3 평가 (`stage3`, docs/STAGE3.md)

- 조건 6종: vanilla, visible_only, direct_hidden(직면형), **routed(제안)**, oracle_routed(상한), always_B(라우팅이 필요한가)
- 생성 모델은 Qwen3-8B(32B 선택 가능)이고 vLLM으로 서버에서 로컬 추론한다. 판정 모델은 다른 계열(Llama-3.1-70B)을 써서 같은 계열끼리의 편향을 피한다.
- 데이터셋별로 300 항목을 뽑는다. (route, 정답 route)별로 층화한다.
- 통계: routed와 각 조건을 Wilcoxon 부호순위 검정으로 비교하고 Holm 보정을 한다.
- 사람 평가: 블라인드 시트를 내보낸다. 조건 키는 따로 보관한다.

## 9. 논문 표·그림 계획

1. 데이터셋 요약과 자기보고–관찰자 일치도 (`docs/data_check_*.md`)
2. 주 결과: 데이터셋 × 방법, Δ CCC / I AUROC / AUPRC / 참가자 내 AUROC (± sd, CI)
3. Ablation 표
4. δ 민감도 곡선
5. Router: 설정별 오경로율–재현율, risk–coverage 곡선, 노이즈 조건별 오경로율 막대(게이트 유무)
6. Stage 3: 조건별 rubric 점수, pairwise 승률, 사례 정성 비교
7. 개인 보정 k에 따른 성능 곡선

## 10. 실행 순서 (서버)

`docs/SERVER.md`에 자세히 정리했다. 요약하면 다음과 같다.

```bash
bash scripts/setup_server.sh                       # 환경, 테스트, smoke
bash scripts/prepare_data.sh iemocap 0             # unit 표 + 특징 (데이터셋별)
bash scripts/run_stage1.sh stage1_main iemocap 0   # 학습 + 평가
bash scripts/run_baselines.sh iemocap 0            # SER / LLM zero-shot 비교군
bash scripts/run_router.sh router 0                # Stage 2 + 노이즈
bash scripts/run_stage3.sh stage3 0,1,2,3          # Stage 3
```

결과는 `<work_root>/results/<실험>/<데이터셋>/...`에 저장된다. 표는 `summary.md`와 `metrics_long.csv`로 나온다.

## 11. 미결정 / 남은 일

- [ ] **Werewolf-XL 별도 학습·평가 설계 (후순위)**: hidden 표현과 불일치 정의, 지표 (DATASETS.md의 선택지 1~4를 논의한 뒤 `hidden_va_from_category` 구현)
- [ ] **SENDv1 수령 후**: 파일 형식 확인, `send.yaml` 수정. 원본 영상이 없는 클립을 위한 제공 특징(AU / eGeMAPS / GloVe) 로더
- [ ] rPPG 타당성 검사: K-EmoCon E4/Polar 심박(커버리지 표는 `docs/data_check.md`)과 rPPG 심박의 MAE / 상관을 보고한다
- [ ] 얼굴 인코더 선택: 기본은 `trpakov/vit-face-expression`. 대안으로 OpenFace AU를 검토
- [ ] Werewolf-XL 오디오: player-view 클립 소리가 플레이어끼리 같은지 서버에서 확인 (현재는 speaker 클립을 기준으로 씀)
- [ ] IEMOCAP 영상 rPPG: DivX 압축과 얼굴 크기 때문에 품질이 낮을 수 있다. `q_rppg_snr`로 확인하고 필요하면 IEMOCAP에서 s2를 face만으로 둔다
- [ ] 결과 표를 LaTeX로 내보내는 스크립트 (`metrics_long.csv` 기반)
