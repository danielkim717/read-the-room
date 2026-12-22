"""Audio I/O: pair debate audio (22.05 kHz stereo float32, both channels = same mix) -> 16 kHz mono."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from ..config import ALL_PAIRS, Paths, pair_name

SR = 16000


def convert_pair(src: Path, dst: Path) -> None:
    x, sr = sf.read(str(src), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), x, SR, subtype="FLOAT")


def convert_all(paths: Paths) -> None:
    src_dir = paths.extracted / "debate_audios"
    for pair in ALL_PAIRS:
        name = pair_name(pair)
        dst = paths.audio16k / f"{name}.wav"
        if dst.exists():
            continue
        print(f"[16k] {name}")
        convert_pair(src_dir / f"{name}.wav", dst)


def load16k(paths: Paths, pair: tuple[int, int]) -> np.ndarray:
    x, sr = sf.read(str(paths.audio16k / f"{pair_name(pair)}.wav"), dtype="float32")
    assert sr == SR
    return x
