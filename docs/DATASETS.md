# 데이터셋 정의와 확인 사항

네 데이터셋을 하나의 **unit 표**(`src/rtr/datasets/base.py`)로 맞춘다. unit 하나가 라벨 하나에 대응하고, 같은 `seq_id`를 가진 unit들이 하나의 인과적 시퀀스가 된다.

- **Visible** = 외부 관찰자가 본 감정, **Hidden** = 본인이 보고한 감정, **Δ = Hidden − Visible**
- valence / arousal은 모두 **[-1, 1]로 정규화**한다 (0 = 중립). 1~5 척도는 (x−3)/2, Werewolf-XL의 −2~2 척도는 x/2로 바꾼다.
- 불일치 라벨은 I = |Δ| ≥ δ_norm으로 정한다. 주 설정은 δ_norm = 0.5이고, 1~5 척도의 δ = 1과 같다.

| | K-EmoCon | IEMOCAP | Werewolf-XL | SENDv1 |
|---|---|---|---|---|
| 상태 | 확보, 특징 추출 완료 (T+A) | 확보 (Z:) | 확보 (Z:, 정리본) | **신청만 함** |
| unit | 5초 창 × 참가자 | 발화 | 클립 × 플레이어 | 5초 창 × 화자 |
| units | 4,036 | 10,039 | 131,688 | (193 클립) |
| Visible | 외부평가자 5명 평균 | 차원 평가자 `A-E*` 평균 (보통 2명) | 평가자 4명 PAD (원점수로 다시 계산) | 관찰자 연속 valence (EWE) |
| Hidden | 본인 (토론 후 회상) | 배우 본인 (자기 turn만) | **본인 범주 18종 + 강도** | 화자 본인 valence |
| Hidden VA 수 | 4,036 | 2,410 (Session 1,2,3,5) | **0 (정의 구현 필요)** | valence만 |
| CCC(hidden, visible) V / A | 0.047 / 0.048 | 0.778 / 0.571 | – | – |
| I_val / I_aro (δ_norm=0.5) | 0.279 / 0.420 | 0.257 / 0.302 | – | – |
| CV 그룹 | 토론 쌍 16 (고정 5-fold) | 세션 5 (leave-one-session-out) | 세션 30 (5-fold) | 화자 (공식 split) |
| 시퀀스 | 참가자 세션 32 | 대화 × 화자 302 | 세션 × 플레이어 270 | 클립 |

자세한 수치는 `python -m rtr.run prepare`가 만드는 `docs/data_check_<dataset>.md`에 있다.

## K-EmoCon

- 기존 v0 파이프라인을 그대로 쓴다: 라벨 표(`data/labels.py`), ASR, diarization, 화자 매핑, 창별 특징(npz). `features/kemocon_export.py`가 npz를 공통 feature store로 바꾼다.
- 상대(partner)가 이 참가자를 평가한 라벨은 `par_valence` / `par_arousal`에 함께 둔다. 제3의 관점으로 분석할 때 쓴다.
- 보조 감정 강도 5종(cheerful, happy, angry, nervous, sad)은 [0, 1]로 바꿔 `vis_emo_*` / `hid_emo_*`에 둔다.
- 영상은 21명만 공개되어 있다. Stream 2(Face + rPPG)는 이 21명에게만 있고, 나머지는 modality 결측으로 처리한다.

## IEMOCAP

**확인한 사실 (2026-12-23, Z:/데이터셋/IEMOCAP)**

1. **`EmoEvaluation/Self-evaluation/*_atr.txt` 파일은 valence와 activation이 뒤집혀 있다 (6 − x).**
   - 2,410 turn 전부에서 본문 평가 파일(`EmoEvaluation/Ses*.txt`)의 `A-F1`/`A-M1` 행이 (6 − val, 6 − act, dom)과 정확히 일치했다.
   - 뒤집힌 파일을 그대로 쓰면 CCC(self, external)가 val −0.770 / act −0.561로 나온다.
   - 본문 행을 쓰면 0.778 / 0.571이 나와 El-Tawil et al. (2026)이 보고한 0.781 / 0.561과 맞는다.
   - → 로더는 본문 파일의 `A-[FM]\d` 행만 읽는다. 이 동작은 `tests/test_pipeline.py::test_iemocap_self_rating_from_main_file`이 지킨다.
2. 자기평가는 **배우가 자기 turn에 매긴 것만** 있다. 상대 turn을 평가한 것은 없으므로 IEMOCAP에는 partner 관점이 없다.
3. 자기평가 수는 Session 1 / 2 / 3 / 5가 각각 759 / 389 / 1,040 / 222이고, **Session 4에는 없다.**
   - leave-one-session-out의 Session 4 fold는 visible 지표만 계산한다. 학습에는 visible 라벨로 쓴다.
4. 1~5 범위 밖 값(0 또는 6)은 미평가로 보고 제외했다. 외부평가 34행, 자기평가 4행이다.
5. 영상(`dialog/avi/DivX/*.avi`)은 720×480 좌우 분할 화면이다.
   - 왼쪽은 파일명의 마커 착용 배우이고(Ses01**F** → 여성), 오른쪽은 상대 배우다.
   - 6개 대화에서 프레임을 직접 확인했다. `face_region`이 left / right로 들어간다.
6. 대화 맥락(`text_ctx`)은 같은 대화에서 상대가 직전에 한 turn의 전사다.

## Werewolf-XL

정리본 README와 `_logs/anomalies.md`의 주의사항을 그대로 따른다.

- **공식 평균 열(`Mean_P_1_2_3_4` 등)은 쓰지 않는다.** 평가자 3의 Arousal이 Pleasure 평균에 섞여 들어가 있다. `Rater1~4_*` 원점수로 다시 계산한다.
- `continuous/evaluator*.csv`의 `Valence` 열은 실제로는 Arousal이다. 로더는 xlsx만 사용한다.
- 클립 × 플레이어 행 131,688개에서 speaker가 14,632개, listener가 117,056개다.
- 본인 범주(`Categorical`, 중국어)는 영어로 바꿨다: neutral, relaxed, puzzled, nervous, happy, satisfied, dissatisfied, suspicious, appreciative, surprised, embarrassed, curious, tired, regretful, dejected, angry, grateful, afraid.
- **자기보고 시간 정렬 규칙을 확인했다.** "클립 시작 시각 이전의 마지막 자기보고 이벤트"를 쓰면 공식 `Categorical` 열과 **99.4%** 일치한다(다른 규칙: 클립 끝 기준 94.3%, 중간 기준 96.7%). 이 규칙으로 강도(1~3)를 붙였다.
- **원본 시간 오류 298개 행**: 172개는 `End`가 비어 있고, 세션 02의 플레이어 09는 `End` 열에 화자 번호(`3`, `2_3`)가 들어가 126개 클립의 길이가 음수다. 클립마다 mp4가 따로 있으므로 이 행들은 `time_ok=False`, `end=NaN`으로 두고 파일 전체를 읽는다.
- `hid_age`: 해당 클립에 붙은 자기보고가 몇 초 전에 기록된 것인지. 중앙값 38초, 90% 165초, 최대 1,113초. 자기보고는 바뀔 때만 기록되는 상태값이라 오래된 보고일수록 현재 감정과 어긋날 수 있다. hidden 정의를 논의할 때 함께 본다.
- 같은 사람이 여러 세션에 나온다(129명 중 70명). `cv.person_disjoint: true`로 두면 시험 fold에 나오는 사람을 학습에서 뺀다.
- 오디오:
  - player-view 클립의 소리는 방 전체 소리다.
  - 말하는 사람의 unit에서만 `audio` / `text`(본인 발화)로 쓴다.
  - 듣는 사람의 unit에서는 같은 소리를 `audio_ctx` / `text_ctx`(맥락)로 쓴다.
  - 발화는 중국어라 Whisper large-v3(zh)로 전사하고, 다국어 감성 인코더(XLM-R)를 쓴다.

### Hidden VA 정의 — **구현 필요 (논의 후 결정)**

본인 라벨은 범주이고 관찰자 라벨은 PAD 차원이라 Δ를 바로 정의할 수 없다. 현재 코드의 처리는 다음과 같다.

- `hid_valence` / `hid_arousal`은 비워 둔다(NaN). `hid_category` / `hid_intensity`만 채운다.
- Werewolf-XL은 visible 학습(반지도)과 범주 분석에만 쓴다. `direct_hid` 같이 hidden VA가 필요한 방법은 자동으로 건너뛴다.
- 정의가 정해지면 `datasets/werewolf.py::hidden_va_from_category`를 구현하고 `configs/datasets/werewolf.yaml: hidden_va`를 지정한다.

검토할 선택지(결정 전):

1. **범주 불일치**: 관찰자 PAD로 범주를 예측하는 분류기를 만들고, 본인 범주와 다르면 불일치로 본다. VA로 사상하지 않는다.
2. **범주 내 기대값**: 같은 본인 범주를 받은 클립들의 관찰자 PAD 분포(학습 fold 기준)를 쓴다. 이 분포에서 얼마나 벗어나는지를 Δ의 대리 지표로 삼는다. 데이터에서 추정하므로 외부 lexicon이 필요 없다.
3. **lexicon 사상 + 강도**: NRC-VAD 같은 규범으로 범주를 VA로 옮기고 강도로 크기를 조절한다. 앞서 문제가 될 수 있다고 본 방식이며, 민감도 분석으로만 쓴다.
4. **관점 차이 분류**: (본인 범주의 valence 극성) ≠ (관찰자 P의 극성)인 경우만 불일치로 둔다. 거칠지만 해석이 쉽다.

## SENDv1 — 미수령

- 공개 정보(Ong et al., IEEE TAFFC 2021; GitHub README)에 따르면 다음과 같다.
  - 193 클립, 화자 49명, 공식 split은 60:20:20(학습 114 / 검증 40 / 시험 39 클립)이다.
  - 관찰자 valence는 −1~1 슬라이더로 0.5초마다 기록했고, 클립당 약 20명이며 EWE로 합친다.
  - 화자 본인의 valence 평정이 접근 표에 있다.
  - 제공 특징은 Emotient AU, eGeMAPS, GloVe(5초 창)다. 원본 영상과 전사는 Share-OK 동의자에게만 있다.
- valence만 있으므로 SEND는 valence 불일치 분석에만 쓴다.
- 데이터를 받으면 다음 순서로 진행한다.
  1. `configs/paths.local.yaml`에 경로를 넣는다.
  2. `python -m rtr.run inspect --dataset send`로 실제 파일 구조를 본다.
  3. `configs/datasets/send.yaml`의 `files.*`(파일 패턴, 열 이름)를 고친다.
  4. `python -m rtr.run prepare --dataset send`를 실행한다.
- 원본 영상이 없는 클립은 제공 특징(AU / eGeMAPS / GloVe)으로 대체한다. 이 변환은 아직 구현되지 않았으므로 데이터를 받은 뒤 `features/`에 추가한다.
