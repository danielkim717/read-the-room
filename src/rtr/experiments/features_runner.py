"""Feature extraction entry: builds the unit feature store for one dataset (GPU server)."""
from __future__ import annotations

from ..config import CONFIG_DIR, load_yaml, work_root
from ..datasets import dataset_config, load_units
from ..features.store import FeatureStore


def run_features(dataset: str, modalities: list[str], device: str = "cuda", force: bool = False) -> None:
    units = load_units(work_root(), dataset)
    dcfg = dataset_config(dataset)
    fcfg = load_yaml(CONFIG_DIR / "stage1.yaml")["features"]
    store = FeatureStore.for_dataset(work_root(), dataset)
    ids_file = store.root / "unit_ids.txt"
    if force or not ids_file.exists() or store.unit_ids() != units.unit_id.astype(str).tolist():
        store.init(units.unit_id.astype(str).tolist())
    if dcfg["features"]["source"] == "kemocon_npz" and "audio_text" in modalities:
        from ..features.kemocon_export import export

        export(units, store)
        modalities = [m for m in modalities if m != "audio_text"]
    from ..features import media

    if "audio_text" in modalities:
        media.extract_audio_text(dataset, units, store, fcfg, dcfg, device)
    vid = units[units.video_path.notna()]
    if "face" in modalities and len(vid):
        media.extract_face(units, store, fcfg, device)
    if "rppg" in modalities and len(vid):
        media.extract_rppg(units, store, dcfg["features"].get("rppg_context_sec", fcfg["rppg_context_sec"]))
    if dcfg["features"]["source"] != "kemocon_npz":
        media.finalize_quality(store)
    else:  # K-EmoCon: v0 quality from the npz + face / rPPG quality parts
        import numpy as np

        q, names = store.quality()
        qd = store.root / "qparts"
        extra = {p.stem: np.load(p) for p in sorted(qd.glob("*.npy"))} if qd.exists() else {}
        store.save_quality({**{n: q[:, i] for i, n in enumerate(names) if n not in extra}, **extra})
    store.update_meta(dataset=dataset, modalities=store.modalities())
    print(f"[features] {dataset}: {store.modalities()} -> {store.root}")
