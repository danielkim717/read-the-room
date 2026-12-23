"""Command line entry: python -m rtr.cli <command> [--config ...]

Pipeline (Stage 1, emotion inference):
  extract      tar.gz -> work_dir/raw
  check        데이터 점검 리포트 -> docs/data_check.md
  labels       5초 창 라벨 테이블 -> work_dir/labels/windows.csv
  audio16k     pair audio -> 16 kHz mono
  asr          faster-whisper (word timestamps) + VAD
  diarize      2-speaker diarization (WavLM x-vector + KMeans)
  mouth        mouth-motion energy from videos (speaker mapping, face detection rate)
  speakermap   diarized speaker -> participant mapping
  features     per-window per-speaker audio/text features (npz; converted by `python -m rtr.run features`)
Training / evaluation / routing for all datasets: `python -m rtr.run` (see README).
"""
from __future__ import annotations

import argparse

from .config import REPO_ROOT, load_config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rtr")
    ap.add_argument("command")
    ap.add_argument("--config", default=None)
    ap.add_argument("--mode", default="full")
    ap.add_argument("--target", default="hid")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--pairs", default=None, help="comma list of first pids, e.g. 1,3")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    paths = cfg["_paths"]
    pairs = None
    if a.pairs:
        pairs = [(int(p), int(p) + 1) for p in a.pairs.split(",")]

    if a.command == "extract":
        from .data.extract import extract_all
        extract_all(paths.raw_dir, paths.extracted)
    elif a.command == "check":
        from .data.check import report
        text = report(paths)
        (REPO_ROOT / "docs" / "data_check.md").write_text(text, encoding="utf-8")
        print(text)
    elif a.command == "labels":
        from .data.labels import build_window_table
        lab = cfg["labels"]
        W = build_window_table(paths, lab["visible_source"], lab["scale_habit_correction"], lab["delta_main"])
        paths.labels.mkdir(parents=True, exist_ok=True)
        W.to_csv(paths.labels / "windows.csv", index=False)
        print(f"{len(W)} windows -> {paths.labels / 'windows.csv'}")
    elif a.command == "audio16k":
        from .audio.io import convert_all
        convert_all(paths)
    elif a.command == "asr":
        from .audio.asr import run_asr
        run_asr(paths, cfg, pairs, a.overwrite)
    elif a.command == "diarize":
        from .audio.diarize import run_diarization
        run_diarization(paths, cfg, pairs, a.overwrite)
    elif a.command == "mouth":
        from .video.mouth import run_mouth
        run_mouth(paths, range(1, 33), a.overwrite)
    elif a.command == "speakermap":
        from .audio.speaker_map import build_speaker_map
        print(build_speaker_map(paths, cfg).to_string(index=False))
    elif a.command == "features":
        from .features.extract import extract_all
        extract_all(paths, cfg, pairs, a.overwrite)
    elif a.command in ("train", "baselines", "evaluate", "export"):
        # v0 K-EmoCon-only training was replaced by the multi-dataset pipeline (same model, unified labels)
        print("이 명령은 통합 파이프라인으로 옮겨졌습니다:\n"
              "  python -m rtr.run prepare  --dataset kemocon\n"
              "  python -m rtr.run features --dataset kemocon --modalities audio_text,face,rppg\n"
              "  python -m rtr.run train    --exp stage1_main --dataset kemocon\n"
              "  python -m rtr.run evaluate --exp stage1_main --dataset kemocon\n"
              "  python -m rtr.run router   --exp router   (Stage 2 레코드: stage2_records.jsonl)")
    else:
        ap.error(f"unknown command {a.command}")


if __name__ == "__main__":
    main()
