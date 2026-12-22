"""Config loading and path helpers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"

EMOTIONS = ["cheerful", "happy", "angry", "nervous", "sad"]
VA = ["arousal", "valence"]


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class Paths:
    raw_dir: Path
    work_dir: Path

    @property
    def extracted(self) -> Path:
        return self.work_dir / "raw"

    @property
    def annotations(self) -> Path:
        return self.extracted / "emotion_annotations"

    @property
    def metadata(self) -> Path:
        return self.extracted / "metadata"

    @property
    def audio16k(self) -> Path:
        return self.work_dir / "audio16k"

    @property
    def asr(self) -> Path:
        return self.work_dir / "asr"

    @property
    def diar(self) -> Path:
        return self.work_dir / "diarization"

    @property
    def labels(self) -> Path:
        return self.work_dir / "labels"

    @property
    def features(self) -> Path:
        return self.work_dir / "features"

    @property
    def runs(self) -> Path:
        return self.work_dir / "runs"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg = load_yaml(path or CONFIG_DIR / "default.yaml")
    cfg["_paths"] = Paths(Path(cfg["paths"]["raw_dir"]), Path(cfg["paths"]["work_dir"]))
    return cfg


def load_folds(path: str | Path | None = None) -> dict[str, list[tuple[int, int]]]:
    raw = load_yaml(path or CONFIG_DIR / "folds.yaml")["folds"]
    return {k: [tuple(p) for p in v] for k, v in raw.items()}


def pair_of(pid: int) -> tuple[int, int]:
    """K-EmoCon pairs are (1,2), (3,4), ..."""
    a = pid if pid % 2 == 1 else pid - 1
    return (a, a + 1)


def pair_name(pair: tuple[int, int]) -> str:
    return f"p{pair[0]}.p{pair[1]}"


ALL_PAIRS = [(i, i + 1) for i in range(1, 33, 2)]
