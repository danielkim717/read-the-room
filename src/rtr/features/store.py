"""Unit-aligned feature store: work_root/<dataset>/features/

  unit_ids.txt          row order (must equal units.csv unit_id order at load time; checked)
  <modality>.npy        (N, D) float32, NaN row = modality missing for that unit
  quality.npy           (N, Q) float32 quality indicators, names in quality.json
  meta.json             encoder names / settings used for extraction

Modalities: text, audio, face, rppg (subject's own signals) and context modalities
text_p / audio_p (K-EmoCon partner), text_ctx / audio_ctx (IEMOCAP / Werewolf-XL conversational context).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


class FeatureStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    @classmethod
    def for_dataset(cls, work_root: Path, dataset: str) -> "FeatureStore":
        return cls(Path(work_root) / dataset / "features")

    # ---------- write ----------
    def init(self, unit_ids: list[str]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "unit_ids.txt").write_text("\n".join(map(str, unit_ids)), encoding="utf-8")

    def save(self, name: str, arr: np.ndarray) -> None:
        n = len(self.unit_ids())
        assert arr.shape[0] == n, f"{name}: {arr.shape[0]} rows, expected {n}"
        np.save(self.root / f"{name}.npy", arr.astype(np.float32))

    def save_quality(self, q: dict[str, np.ndarray]) -> None:
        names = list(q)
        self.save("quality", np.stack([np.asarray(q[k], dtype=np.float32) for k in names], 1))
        (self.root / "quality.json").write_text(json.dumps(names), encoding="utf-8")

    def update_meta(self, **kw) -> None:
        f = self.root / "meta.json"
        meta = json.loads(f.read_text()) if f.exists() else {}
        meta.update(kw)
        f.write_text(json.dumps(meta, indent=1), encoding="utf-8")

    # ---------- read ----------
    def unit_ids(self) -> list[str]:
        return (self.root / "unit_ids.txt").read_text(encoding="utf-8").split("\n")

    def modalities(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.npy") if p.stem != "quality")

    def load(self, name: str, mmap: bool = True) -> np.ndarray:
        return np.load(self.root / f"{name}.npy", mmap_mode="r" if mmap else None)

    def quality(self) -> tuple[np.ndarray, list[str]]:
        f = self.root / "quality.npy"
        if not f.exists():
            return np.zeros((len(self.unit_ids()), 0), np.float32), []
        return np.load(f), json.loads((self.root / "quality.json").read_text())

    def aligned(self, units: pd.DataFrame, mods: list[str]) -> tuple[dict[str, np.ndarray], np.ndarray, list[str]]:
        """Return features re-ordered to `units` rows (NaN rows for units missing in the store)."""
        ids = self.unit_ids()
        pos = pd.Series(np.arange(len(ids)), index=ids)
        idx = pos.reindex(units.unit_id.astype(str)).to_numpy()
        have = np.isfinite(idx)
        ii = np.where(have, idx, 0).astype(int)

        def take(a):
            out = np.asarray(a[ii], dtype=np.float32)
            out[~have] = np.nan
            return out

        feats = {m: take(self.load(m)) for m in mods if (self.root / f"{m}.npy").exists()}
        q, qn = self.quality()
        q = take(q) if q.shape[1] else np.zeros((len(units), 0), np.float32)
        return feats, np.nan_to_num(q, nan=0.0), qn
