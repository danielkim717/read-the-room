# 서버 실행 가이드

이 PC에서는 코드만 만들고 CPU 테스트까지만 돌린다. 특징 추출과 학습, LLM 추론은 서버(GPU)에서 이 레포를 받아 실행한다.

## 0. 처음 한 번

```bash
git clone https://github.com/danielkim717/read-the-room.git && cd read-the-room
git checkout exp/multidataset-env        # main 에 합치기 전까지
bash scripts/setup_server.sh             # conda env 'rtr', torch(CUDA), 패키지, ffmpeg, pytest, smoke
```

`configs/paths.local.yaml`을 서버 경로에 맞게 고친다(git에는 올라가지 않는다). 환경변수로 덮어써도 된다.

```yaml
work_root: /data/rtr_work
datasets:
  kemocon:  {raw: /data/K-EmoCon, work: /data/K-EmoCon_work}
  iemocap:  {raw: /data/IEMOCAP}
  # werewolf: {raw: /data/Werewolf-XL}   후순위 (별도 설계 후)
  # send:     {raw: /data/SENDv1}        수령 후 추가
```

`python -m rtr.run paths`로 최종 경로를 확인한다. `python -m rtr.run smoke`가 통과하면 환경 준비가 끝난 것이다(합성 데이터로 Stage 1, Router, Stage 3(echo)까지 1분 정도 걸린다).

## 1. 데이터 준비 + 특징

현재 대상은 K-EmoCon과 IEMOCAP이다. Werewolf-XL은 학습·평가 방식을 따로 설계한 뒤 진행하고, SENDv1은 데이터를 받은 뒤 추가한다.

```bash
bash scripts/prepare_data.sh iemocap 0                       # prepare + audio_text,face,rppg
bash scripts/prepare_data.sh kemocon 2 audio_text,face,rppg  # audio_text = 기존 npz 변환
```

- K-EmoCon은 오디오 전처리를 먼저 끝내야 한다. 기존 명령 `python -m rtr.cli extract / labels / audio16k / asr / diarize / mouth / speakermap / features`가 끝나 있어야 한다. 노트북에서 만든 `K-EmoCon_work`를 서버로 복사해도 된다.
- 특징 추출은 시퀀스 단위로 `features/cache/`에 저장된다. 중단되면 같은 명령을 다시 실행하면 이어서 진행된다.
- 결과: `<work_root>/<dataset>/units.csv`, `features/{audio,text,...}.npy`, `quality.npy`

## 2. Stage 1

```bash
bash scripts/run_stage1.sh stage1_main iemocap 0
bash scripts/run_stage1.sh stage1_main kemocon 1
bash scripts/run_stage1.sh stage1_ablation all 2
bash scripts/run_stage1.sh stage1_delta all 3
bash scripts/run_stage1.sh stage1_uncertainty all 0
```

- 끝난 (dataset, method, seed)는 건너뛴다. 다시 돌리려면 `"--force"`를 붙인다.
- 일부만 돌리려면 4번째 인자를 쓴다: `"--method ours,joint --seed 0"`
- 결과: `results/<exp>/<dataset>/<sweep>/<method>/seed<k>/{predictions.csv, F*.pt, train_log.json}`, 평가 `summary.md`, `metrics.json`, `results/<exp>/metrics_long.csv`

## 3. 외부 비교군

```bash
bash scripts/run_baselines.sh iemocap 0
```

`results/baselines/<dataset>/{ser_zeroshot, ser_linear, llm_zeroshot}/seed0/predictions.csv`가 Stage 1과 같은 형식으로 나온다. `python -m rtr.run evaluate --exp stage1_main`을 실행하면 이 예측들도 같은 표에 들어간다(`stage1_main.yaml: external_baselines`). 그러려면 evaluate보다 먼저 실행해야 한다.

## 4. Stage 2 Router + 노이즈

```bash
bash scripts/run_router.sh router 0
```

- `results/router/<dataset>/<method>/seed<k>/routes_<조건>.csv`, `stage2_records.jsonl` (스키마 `docs/stage1_output_schema.json` v0.2)
- `results/router/router_long.csv`, `summary.md`

## 5. Stage 3

```bash
bash scripts/run_stage3.sh stage3 0,1,2,3            # (epitome-train) -> generate -> epitome -> judge -> export
```

- vLLM GPU 메모리(bf16 기준): Qwen3-8B는 약 20 GB(1장), 32B는 약 70 GB(2장), Llama-3.1-70B 판정 모델은 약 150 GB(4장, `tensor_parallel_size: 4`)
- GPU가 부족하면 `configs/experiments/stage3.yaml`의 judge 모델을 바꾼다.
- EPITOME 분류기는 처음 한 번 학습한다: `<work_root>/models/epitome/{ER,IP,EX}`, 시험 성능 `test_metrics.md`. 데이터는 GitHub 공개본을 내려받는다.
- 결과: `results/stage3/<dataset>/{responses.jsonl, epitome.csv, judgments.jsonl, judge_summary.md, human_eval/}`

## 6. 결과 가져오기

결과 폴더에는 데이터에서 나온 값(예측, 전사 일부)이 들어 있다. EULA 때문에 **결과 폴더를 git에 올리지 않는다.** 표(`summary.md`, `metrics_long.csv`)만 따로 옮긴다.

## 문제 해결

| 증상 | 확인 |
|---|---|
| `no features at ...` | `prepare_data.sh`를 먼저 실행 |
| `raw path for dataset 'send' is not set` | SEND 미수령. `paths.local.yaml` 확인 |
| ffmpeg 오류 (Werewolf / IEMOCAP 오디오) | `conda install -c conda-forge ffmpeg` |
| vLLM 설치 실패 | torch / CUDA 버전에 맞는 vLLM 휠 설치 (`pip install vllm==<버전>`). 안 되면 `backend.kind: hf` |
| GPU 메모리 부족 (Werewolf 학습) | `configs/stage1.yaml: train.batch_seqs` 를 4로 줄임 |
