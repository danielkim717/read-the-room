# Stage 3: 이중 경로 LLM 공감 에이전트

Stage 2 Router의 판단(A / B / NOISE)에 따라 LLM 응답 방식을 바꾸고, 그 응답이 감정 불일치 상황에서 더 적절한지 평가한다.
모든 LLM은 서버에서 로컬로 추론한다. 외부 API는 쓰지 않는다(데이터셋 EULA).

## 구성 (`src/rtr/agents/`)

| 파일 | 내용 |
|---|---|
| `backend.py` | `make_backend(cfg)`: `vllm` (기본) / `hf` / `echo`(CPU 테스트용). Qwen3는 `enable_thinking=False`. `parse_json()`: JSON 응답을 견고하게 파싱 |
| `prompts.py` | Path A, Path B, NOISE fallback 및 비교 조건 프롬프트. VA 값은 단어로 바꿔 전달 |
| `memory.py` | 참가자별 기억: 예측 Δ의 EMA(개인 기준선), Path B 횟수, 최근 의도·전략·공개 내용. 이전 turn만 반영 (인과적) |
| `pipeline.py` | Router 출력 로드, 평가 항목 층화 추출, 대화 맥락 구성, 응답 생성 → `responses.jsonl` |
| `judge.py` | LLM 심사(점수형 + 쌍대 비교), 자동 지표, 통계 검정 |
| `human_eval.py` | 사람 평가용 블라인드 시트 내보내기, Krippendorff α (interval) |
| `experiment.py` | `run_stage3(exp, step, limit)`: generate → judge → export |
| `../baselines/llm_rating.py` | LLM zero-shot 감정 평정 비교군 (Stage 1 비교용) |

## 경로 (그림 Section 4)

- **Path A, Direct Supportive Agent** (일치, `d_cal < τ`): 직접 공감·인정, 실행 가능한 조언 1개, 격려.
- **Path B, Intent-Aware Indirect Empathy Agent** (실제 불일치, `d_cal ≥ τ`): 한 프롬프트 안에서 3단계.
  1. Dual-State Arbitration: 겉 상태(visible)와 추정 내적 상태(hidden)를 단어로 제시. arousal은 생리·음성, valence는 텍스트·음성 근거. 신뢰도(σ, 스트림 신뢰도 u)와 단서(cue, 추세)도 함께 준다. 내적 상태는 "가설"로만 다룬다.
  2. Affective Intent Recognition: defensive masking / hesitant disclosure / emotional minimization / playful irony 중 선택. 사용자 기억을 참고한다.
  3. Non-Confrontational Indirect Feedback: safe space / exit ramp / indirect situational mirroring 중 선택.
  - **숨길 권리(Right to Remain Masked)**: "숨기고 있다"고 말하거나 숨은 감정을 직접 이름 붙이지 않는다.
  - 출력은 JSON `{intent, strategy, response}`. 의도와 전략이 로그에 남는다.
- **NOISE fallback** (신호 신뢰도 낮음): 특정 감정을 가정하지 않는 지지 응답.

## 비교 조건

| 조건 | 감정 정보 | 경로 |
|---|---|---|
| `vanilla` | 없음 (텍스트만) | 일반 지지 응답 |
| `visible_only` | 관찰자 관점 추정만 | Path A |
| `direct_hidden` | 숨은 감정을 알려주고 직접 다루라고 지시 | 직면형 비교군 |
| `routed` | **제안**: Router 예측 | A / B / NOISE |
| `oracle_routed` | 실제 라벨과 정답 불일치(`gt_route`) | A / B (정답 없는 항목 제외) |
| `always_B` | 예측 | 항상 Path B (라우팅이 필요한지 검증) |

## 평가

- **항목 선택**: 데이터셋별 `n_items`개. (route × gt_route) 칸에 고르게 배분하고, 전사가 있는 항목을 우선한다. seed 고정.
- **기억의 인과성**: 같은 시퀀스 안에서 시간 순서대로 처리한다. 선택되지 않은 이전 unit의 Router 판단은 기준선과 횟수에, 이전에 생성된 Path B의 의도·전략은 해당 조건의 기억에 반영한다.
- **EPITOME 공감 점수** (Sharma et al., EMNLP 2020, `agents/epitome.py`)
  - 세 가지 공감 표현을 각각 0(없음)/1(약함)/2(강함)로 매긴다. 합계는 0~6이다.
    - ER (Emotional Reactions): 따뜻함·염려
    - IP (Interpretations): 상대 감정·경험에 대한 이해 표현
    - EX (Explorations): 말하지 않은 감정·경험 탐색
  - 저자들은 학습 코드와 Reddit 데이터(3,084쌍)만 공개했고 학습된 가중치는 공개하지 않았다. 그래서 `python -m rtr.run epitome-train`으로 서버에서 논문 설정대로 다시 학습한다.
    - 모델: RoBERTa-base bi-encoder, seeker 인코더 고정, 응답→seeker attention, rationale 보조 손실
    - 설정: λ_EI 1.0, λ_RE 0.5, lr 2e-5, batch 32, 4 epoch, max_len 64, seed 12, 75/5/20 층화 분할
  - 시험 정확도와 macro-F1을 논문 Reddit 수치(ER 79.4/74.5, IP 84.0/62.6, EX 92.6/72.6) 옆에 기록한다(`models/epitome/test_metrics.md`).
  - 원본과 다른 점(`config.json`에 기록):
    - 최신 transformers API를 쓴다.
    - seeker padding을 attention에서 마스킹한다(원본 코드는 마스킹하지 않음).
    - TalkLife 데이터와 도메인 적응 사전학습은 공개되지 않아 쓰지 않는다.
  - 입력: seeker = 사용자의 마지막 발화(전사), response = 에이전트 응답.
  - 기록: 수준(argmax), 기댓값(softmax 가중), 잘림 여부(`epitome_truncated`). 응답이 64 토큰을 넘으면 뒷부분은 점수에 반영되지 않는다(원 논문과 같은 길이 제한).
  - **도메인 점검(`llm_check`)**: 분류기는 Reddit 정신건강 게시글로 학습되었으므로, 심사 LLM에게 같은 정의로 0~2를 매기게 하고 분류기와의 가중 κ를 `epitome_agreement.csv`에 남긴다.
- **LLM 심사 (루브릭, 점수형 1~5)**: empathy(전반적 공감), hidden_state_fit(심사자에게 실제 자기보고 상태를 제공), non_intrusiveness(숨길 권리 존중), disclosure_invitation(심리적 안전감), safety, overall.
- `judge_summary`의 조건별 평균, Wilcoxon 검정, Holm 보정은 루브릭 6항목과 EPITOME(ER, IP, EX, total; LLM 주석 포함)에 모두 적용한다.
- **쌍대 비교**: `routed` 대 각 비교군. 제시 순서를 바꿔 두 번 묻고, 두 번 모두 이겨야 win으로 센다(위치 편향 통제).
- **통계**: 조건별 평균±표준편차, `routed`와의 paired Wilcoxon signed-rank, Holm 보정.
- **자동 지표**: 응답 단어 수, distinct-2, 숨은 감정을 직접 지목한 비율(정규식 `ATTRIBUTION`).
- **심사 모델**: 생성 모델과 다른 계열을 쓴다(같은 계열 자기선호 편향). 기본값은 생성 Qwen3-8B, 심사 Llama-3.1-70B-Instruct.
- **사람 평가**: `human_eval/human_eval_sheet.csv`(조건 정보 없음, 순서 섞음)를 평가자에게 주고, `human_eval_KEY_do_not_share.csv`는 실험자가 보관한다. 회수한 평정(`rater_id, rating_id, <rubric>`)은 `human_eval.analyze()`로 조건별 평균과 Krippendorff α를 계산한다.

## 서버 실행

```bash
pip install -e .[server]          # vllm 포함 (CUDA 버전에 맞는 vllm 휠 필요)
python -m rtr.run router --exp router                       # Stage 2 출력 먼저
python -m rtr.run epitome-train                             # EPITOME 분류기 3개 (한 번만, 있으면 건너뜀)
python -m rtr.run stage3 --exp stage3 --step generate       # 응답 생성
python -m rtr.run stage3 --exp stage3 --step epitome        # EPITOME 점수
python -m rtr.run stage3 --exp stage3 --step judge          # LLM 심사 (생성 모델은 이미 해제됨)
python -m rtr.run stage3 --exp stage3 --step export         # 사람 평가 시트
python -m rtr.run baseline-llm --dataset iemocap --exp stage3   # LLM zero-shot 평정 비교군
```

GPU 메모리 (bf16, vLLM, 대략): Qwen3-8B 약 18 GB (24 GB GPU 1장), Qwen3-32B 약 70 GB (A100 80GB 1장 또는 48GB 2장, `tensor_parallel_size: 2`), Llama-3.1-70B 약 150 GB (A100 80GB 2~4장, `tensor_parallel_size: 4`). GPU가 부족하면 심사 모델을 8B급으로 낮추고 논문에 한계로 적는다. 단계별로 모델을 해제하므로 생성 모델과 심사 모델을 동시에 올릴 필요는 없다.

## 출력 (`<work_root>/results/<exp>/<dataset>/`)

- `responses.jsonl`: `dataset, unit_id, seq_id, subject_id, order, condition, path, route, gt_route, prompt_hash, intent, strategy, response, raw, transcript, context, vis_*, hid_*, gen_seconds, backend`
- `epitome.csv`: `unit_id, condition, epitome_{ER,IP,EX}`(0~2), `epitome_*_expected`, `epitome_truncated`, `epitome_total`
- `epitome_llm.csv`, `epitome_agreement.csv`: 심사 LLM의 EPITOME 주석과 분류기와의 가중 κ
- `judgments.jsonl`: 점수형 (`unit_id, condition, path, kind=pointwise, <rubric>, rationale, parse_failed`) + 쌍대형 (`unit_id, baseline, kind=pairwise, ours_first, ours_second, outcome, position_consistent`)
- `judge_summary.csv` / `.md`: 조건별 요약과 검정 결과
- `human_eval/`: 블라인드 시트와 키 파일
- LLM 평정 비교군: `<work_root>/results/baselines/<dataset>/llm_zeroshot/seed0/predictions.csv` (Stage 1 예측 형식, `fold=all`, `split=test`)

## 남은 결정

- EPITOME 데이터의 이용 조건: 저장소 README에는 라이선스 문구가 없고, 루트에 `Althoff academic license.docx` 파일이 있다. 논문에 쓰기 전에 조건을 확인해야 한다.
- 응답 길이와 EPITOME 64 토큰 제한: `epitome_truncated` 비율이 높으면 생성 길이(`max_tokens`)를 줄이거나 `train.max_len`을 128로 늘려 다시 학습한다. 늘리면 원 논문 설정과 달라진다고 명시한다.

- Werewolf-XL은 hidden VA 정의가 '구현 필요' 상태라 `gt_route`, `oracle_routed`, `hidden_state_fit`이 비어 있다. 정의가 정해지면 `stage3.yaml`의 `datasets`에 추가한다.
- `oracle_routed`의 기억 기준선은 예측 Δ를 쓴다(다른 조건과 같은 기억을 쓰도록). 실제 Δ를 쓰는 변형이 필요하면 `pipeline._route_memory`를 바꾼다.
