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
  features     per-window per-speaker audio/text features
  train        pair-grouped CV  (--mode full|joint|direct --target vis|hid)
  baselines    direct_vis + direct_hid + joint
  evaluate     metrics for all available runs -> runs/metrics.json, runs/summary.md
  export       Stage-2 input JSONL from the 'full' run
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
    elif a.command == "train":
        from .stage1.train import run_cv
        run_cv(paths, cfg, a.mode, a.target, a.tag)
    elif a.command == "baselines":
        from .stage1.train import run_cv
        run_cv(paths, cfg, "direct", "vis")
        run_cv(paths, cfg, "direct", "hid")
        run_cv(paths, cfg, "joint")
    elif a.command == "evaluate":
        from .data.labels import build_window_table
        from .stage1.evaluate import evaluate, summary_table
        lab = cfg["labels"]
        W = build_window_table(paths, lab["visible_source"], lab["scale_habit_correction"], lab["delta_main"])
        res = evaluate(paths, W, cfg["eval"]["bootstrap"])
        for sub in ("self_speaking", "all", "listening", "excl_P3P4"):
            print(summary_table(res, sub), "\n")
    elif a.command == "export":
        import pandas as pd
        from .stage1.infer import export_jsonl
        P = pd.read_csv(paths.runs / "full" / "predictions.csv")
        P = P[P.split == "test"]
        export_jsonl(P, paths.runs / "full" / "stage1_output.jsonl")
        print(f"{len(P)} records -> {paths.runs / 'full' / 'stage1_output.jsonl'}")
    else:
        ap.error(f"unknown command {a.command}")


if __name__ == "__main__":
    main()
