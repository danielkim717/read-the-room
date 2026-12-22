"""ASR with faster-whisper (word timestamps) + Silero VAD speech regions (bundled in faster-whisper)."""
from __future__ import annotations

import json

from ..config import ALL_PAIRS, Paths, pair_name
from .io import SR, load16k


def run_vad(audio) -> list[tuple[float, float]]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    ts = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=300, speech_pad_ms=100))
    return [(t["start"] / SR, t["end"] / SR) for t in ts]


def run_asr(paths: Paths, cfg: dict, pairs=None, overwrite: bool = False) -> None:
    from faster_whisper import WhisperModel

    a = cfg["asr"]
    model = None
    paths.asr.mkdir(parents=True, exist_ok=True)
    for pair in pairs or ALL_PAIRS:
        out = paths.asr / f"{pair_name(pair)}.json"
        if out.exists() and not overwrite:
            continue
        if model is None:
            model = WhisperModel(a["model"], device="cpu", compute_type=a["compute_type"])
        audio = load16k(paths, pair)
        print(f"[asr] {pair_name(pair)} ({len(audio) / SR:.0f}s)")
        segs, info = model.transcribe(audio, language=a.get("language", "en"), beam_size=a["beam_size"],
                                      word_timestamps=True, vad_filter=True, condition_on_previous_text=False)
        segments = []
        for s in segs:
            segments.append({
                "start": s.start, "end": s.end, "text": s.text,
                "avg_logprob": s.avg_logprob, "no_speech_prob": s.no_speech_prob,
                "words": [{"start": w.start, "end": w.end, "word": w.word, "prob": w.probability}
                          for w in (s.words or [])],
            })
        result = {"pair": pair_name(pair), "model": a["model"], "duration": len(audio) / SR,
                  "vad": run_vad(audio), "segments": segments}
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


def load_asr(paths: Paths, pair) -> dict:
    return json.loads((paths.asr / f"{pair_name(pair)}.json").read_text(encoding="utf-8"))
