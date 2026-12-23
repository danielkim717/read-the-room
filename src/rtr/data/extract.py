"""Extract K-EmoCon tar.gz archives into work_dir/raw (safely, skipping macOS '._' files)."""
from __future__ import annotations

import tarfile
from pathlib import Path

ARCHIVES = [
    "metadata",
    "data_quality_tables",
    "emotion_annotations",
    "neurosky_polar_data",
    "e4_data",
    "debate_audios",
    "debate_recordings",
]


def _safe_members(tar: tarfile.TarFile, dest: Path):
    dest = dest.resolve()
    for m in tar:
        name = Path(m.name)
        if name.name.startswith("._") or not (m.isfile() or m.isdir()):
            continue
        target = (dest / name).resolve()
        if dest not in target.parents and target != dest:
            raise RuntimeError(f"unsafe path in archive: {m.name}")
        yield m


def extract_all(raw_dir: Path, out_dir: Path, names: list[str] | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in names or ARCHIVES:
        src = raw_dir / f"{name}.tar.gz"
        if not src.exists():
            print(f"[skip] {src.name} not found")
            continue
        if (out_dir / name).exists() and any((out_dir / name).iterdir()):
            print(f"[skip] {name} already extracted")
            continue
        print(f"[extract] {src.name}")
        with tarfile.open(src, "r:gz") as tar:
            tar.extractall(out_dir, members=_safe_members(tar, out_dir))
