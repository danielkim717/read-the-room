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


DATASETS = ["kemocon", "iemocap", "werewolf", "send"]   # every adapter (explicit --dataset <name> still works)
# Current experiments (2026-12): only the datasets where self and observer rate on the SAME VA instrument.
#   werewolf: deferred, needs its own training / evaluation design (categorical self-report vs PAD observers),
#             see the note at the top of datasets/werewolf.py
#   send:     excluded until the data is received; added and designed then (datasets/send.py)
ACTIVE_DATASETS = ["kemocon", "iemocap"]


def machine_paths() -> dict[str, Any]:
    """Machine-specific data locations.

    Order: configs/paths.local.yaml (gitignored, per machine) > configs/paths.example.yaml.
    Environment overrides: RTR_WORK_ROOT, RTR_<DATASET>_RAW (e.g. RTR_IEMOCAP_RAW), RTR_KEMOCON_WORK.
    """
    import os

    local = CONFIG_DIR / "paths.local.yaml"
    mp = load_yaml(local if local.exists() else CONFIG_DIR / "paths.example.yaml")
    mp.setdefault("datasets", {})
    if os.environ.get("RTR_WORK_ROOT"):
        mp["work_root"] = os.environ["RTR_WORK_ROOT"]
    for ds in DATASETS:
        d = mp["datasets"].setdefault(ds, {})
        for key in ("raw", "work"):
            env = os.environ.get(f"RTR_{ds.upper()}_{key.upper()}")
            if env:
                d[key] = env
    mp["_source"] = str(local if local.exists() else CONFIG_DIR / "paths.example.yaml")
    return mp


def work_root() -> Path:
    return Path(machine_paths()["work_root"])


def dataset_raw(ds: str) -> Path:
    raw = machine_paths()["datasets"].get(ds, {}).get("raw")
    if not raw:
        raise FileNotFoundError(f"raw path for dataset '{ds}' is not set (configs/paths.local.yaml or RTR_{ds.upper()}_RAW)")
    return Path(raw)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """K-EmoCon preprocessing config. paths.local.yaml (datasets.kemocon.raw / .work) overrides default.yaml paths."""
    cfg = load_yaml(path or CONFIG_DIR / "default.yaml")
    km = machine_paths()["datasets"].get("kemocon", {})
    raw = km.get("raw") or cfg["paths"]["raw_dir"]
    work = km.get("work") or cfg["paths"]["work_dir"]
    cfg["_paths"] = Paths(Path(raw), Path(work))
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
