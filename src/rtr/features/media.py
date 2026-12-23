"""Unit-level feature extraction from raw media (IEMOCAP, Werewolf-XL, SEND; face / rPPG also for K-EmoCon). GPU server.

Modalities written to the feature store (features/store.py):
  audio      subject's own speech: WavLM layer-average, mean || std over the unit                        (1536)
  text       subject's own words: text encoder pooled hidden || class logits                            (H + C)
  audio_ctx  room / partner audio when the subject is not the speaker (Werewolf-XL listener clips)
  text_ctx   conversational context text (IEMOCAP: partner's previous turn; Werewolf-XL: current speaker's words)
  face       facial-expression encoder on sampled face crops, mean || std of [pooled || logits]
  rppg       POS pulse features over the past `rppg_context_sec` seconds of the subject's face (causal)
Quality parts (features/qparts/*.npy -> quality.npy): has_audio, has_text, speech_sec, asr_conf, n_words, has_face,
face_rate, has_rppg, rppg_snr, is_speaker.

Every extractor caches per sequence / session under features/cache/<modality>/ so an interrupted job resumes.
Requires on the server: ffmpeg (audio from mp4/avi), opencv-python, faster-whisper (ASR), transformers.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .rppg import FEATURE_NAMES as RPPG_NAMES
from .rppg import rppg_features, skin_roi
from .store import FeatureStore

SR = 16000


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(s))


# ------------------------------------------------------------------ audio
def load_audio(path: str, start: float | None = None, end: float | None = None) -> np.ndarray:
    p = Path(path)
    if p.suffix.lower() in (".wav", ".flac"):
        import soundfile as sf
        from scipy.signal import resample_poly

        info = sf.info(str(p))
        s = int((start or 0) * info.samplerate)
        e = int(end * info.samplerate) if end and np.isfinite(end) else -1
        x, sr = sf.read(str(p), start=s, stop=None if e < 0 else e, dtype="float32", always_2d=True)
        x = x.mean(1)
        if sr != SR:
            g = np.gcd(sr, SR)
            x = resample_poly(x, SR // g, sr // g).astype(np.float32)
        return x
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    if end and np.isfinite(end):
        cmd += ["-t", f"{max(end - (start or 0), 0.05):.3f}"]
    cmd += ["-i", str(p), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True, check=False)
    return np.frombuffer(out.stdout, dtype=np.float32).copy()


class AudioEncoder:
    def __init__(self, model_name: str, layers, device: str):
        import torch
        from transformers import AutoFeatureExtractor, WavLMModel

        self.torch, self.device, self.layers = torch, device, layers
        self.fe = AutoFeatureExtractor.from_pretrained(model_name)
        self.model = WavLMModel.from_pretrained(model_name).to(device).eval()
        self.dim = 2 * self.model.config.hidden_size

    def __call__(self, x: np.ndarray, max_sec: float = 30.0) -> np.ndarray:
        if len(x) < SR * 0.3:
            return np.full(self.dim, np.nan, np.float32)
        x = x[: int(max_sec * SR)]
        with self.torch.inference_mode():
            inp = self.fe(x, sampling_rate=SR, return_tensors="pt").to(self.device)
            hs = self.model(**inp, output_hidden_states=True).hidden_states
            h = self.torch.stack([hs[i] for i in self.layers]).mean(0)[0].float()
            return self.torch.cat([h.mean(0), h.std(0)]).cpu().numpy().astype(np.float32)


class ASR:
    def __init__(self, model: str, language: str, device: str):
        from faster_whisper import WhisperModel

        self.lang = language
        self.model = WhisperModel(model, device="cuda" if device.startswith("cuda") else "cpu",
                                  compute_type="float16" if device.startswith("cuda") else "int8")

    def __call__(self, x: np.ndarray) -> tuple[str, float, int]:
        if len(x) < SR * 0.3:
            return "", np.nan, 0
        segs, _ = self.model.transcribe(x, language=self.lang, beam_size=5, word_timestamps=True, vad_filter=True)
        words = [w for s in segs for w in (s.words or [])]
        text = "".join(w.word for w in words).strip()
        return text, float(np.mean([w.probability for w in words])) if words else np.nan, len(words)


# ------------------------------------------------------------------ video
def _crop_region(frame, region: str | None):
    if region in ("left", "right"):  # IEMOCAP split screen: two 360-wide panels in a 720x480 frame
        h, w = frame.shape[:2]
        return frame[:, : w // 2] if region == "left" else frame[:, w // 2:]
    return frame


class FaceDetector:
    def __init__(self):
        import cv2

        self.cv2 = cv2
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def __call__(self, frame):
        g = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2GRAY)
        scale = 480.0 / max(g.shape[1], 1) if g.shape[1] > 480 else 1.0
        gs = self.cv2.resize(g, None, fx=scale, fy=scale) if scale != 1.0 else g
        faces = self.cascade.detectMultiScale(gs, 1.1, 5, minSize=(24, 24))
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        return tuple(int(round(v / scale)) for v in (x, y, w, h))


def read_frames(path: str, start: float, end: float | None, region: str | None, fps_out: float | None):
    """Yield (t, frame) for frames in [start, end); fps_out=None -> every frame."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    end = end if end is not None and np.isfinite(end) else n / fps
    cap.set(cv2.CAP_PROP_POS_MSEC, max(start, 0) * 1000.0)
    step = 1 if fps_out is None else max(1, int(round(fps / fps_out)))
    i = 0
    while True:
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if t >= end:
            break
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, fr = cap.retrieve()
            if ok:
                yield t, _crop_region(fr, region), fps
        i += 1
    cap.release()


class FaceEncoder:
    def __init__(self, model_name: str, device: str):
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self.torch, self.device = torch, device
        self.proc = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForImageClassification.from_pretrained(model_name).to(device).eval()
        self.dim = 2 * (self.model.config.hidden_size + self.model.config.num_labels)

    def __call__(self, crops: list) -> np.ndarray:
        if not crops:
            return np.full(self.dim, np.nan, np.float32)
        rgb = [c[:, :, ::-1] for c in crops]
        with self.torch.inference_mode():
            inp = self.proc(images=rgb, return_tensors="pt").to(self.device)
            o = self.model(**inp, output_hidden_states=True)
            pooled = o.hidden_states[-1][:, 0].float()
            f = self.torch.cat([pooled, o.logits.float()], 1)
            return self.torch.cat([f.mean(0), f.std(0, unbiased=False)]).cpu().numpy().astype(np.float32)


# ------------------------------------------------------------------ per-modality jobs
def _cache(store: FeatureStore, mod: str, key: str) -> Path:
    d = store.root / "cache" / mod
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{_safe(key)}.npz"


def _assemble(store: FeatureStore, units: pd.DataFrame, mod: str, groups: dict, dim_hint: int | None = None):
    """Collect cached per-group arrays (keys: <mod>, q_<name>) into unit-aligned arrays and save."""
    N = len(units)
    pos = pd.Series(np.arange(N), index=units.unit_id.astype(str))
    feats, qs = None, {}
    for key in groups:
        f = _cache(store, mod, key)
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        idx = pos.reindex(z["unit_id"].astype(str)).to_numpy()
        ok = np.isfinite(idx)
        idx = idx[ok].astype(int)
        if mod in z.files:
            if feats is None:
                feats = np.full((N, z[mod].shape[1]), np.nan, np.float32)
            feats[idx] = z[mod][ok]
        for k in z.files:
            if k.startswith("q_"):
                qs.setdefault(k[2:], np.zeros(N, np.float32))[idx] = np.nan_to_num(z[k][ok])
    if feats is not None:
        store.save(mod, feats)
    for k, v in qs.items():
        (store.root / "qparts").mkdir(exist_ok=True)
        np.save(store.root / "qparts" / f"{k}.npy", v)
    return feats


def finalize_quality(store: FeatureStore) -> None:
    qd = store.root / "qparts"
    parts = {p.stem: np.load(p) for p in sorted(qd.glob("*.npy"))} if qd.exists() else {}
    if parts:
        store.save_quality(parts)


def _ctx_previous_partner_text(units: pd.DataFrame) -> pd.Series:
    """IEMOCAP: transcript of the partner's most recent turn that started before this turn (same dialog)."""
    out = pd.Series(None, index=units.index, dtype=object)
    for _, g in units.groupby("dialog"):
        g = g.sort_values("start")
        last = {}
        for i, r in g.iterrows():
            spk = r.unit_id.split("_")[-1][0]
            other = "M" if spk == "F" else "F"
            out[i] = last.get(other)
            last[spk] = r.transcript
    return out


def extract_audio_text(dataset: str, units: pd.DataFrame, store: FeatureStore, fcfg: dict, dcfg: dict, device: str):
    """Own audio/text (+ context) for media datasets. Werewolf-XL: one job per (session, clip) shared by 9 players."""
    aenc = AudioEncoder(fcfg["audio_model"], fcfg["audio_layers"], device)
    from .extract import TextEncoder

    tenc = TextEncoder(dcfg["features"]["text_model"])
    asr_cfg = dcfg["features"].get("asr")
    asr = ASR(asr_cfg["model"], asr_cfg["language"], device) if asr_cfg else None

    if dataset == "werewolf":
        units = units.copy()
        units["clip_key"] = units.unit_id.str.split("_").str[0] + "_" + units["order"].astype(str)
        groups = {s: g for s, g in units.groupby("session")}
        raw = Path(units.video_path.iloc[0]).parents[4]  # <raw>/video/player_view/sessionSS/playerPP/x.mp4
        for sess, g in groups.items():
            cf = _cache(store, "audio_text", sess)
            if cf.exists():
                continue
            res = {"unit_id": [], "audio": [], "text": [], "audio_ctx": [], "text_ctx": [], "q_has_audio": [],
                   "q_has_text": [], "q_asr_conf": [], "q_n_words": [], "q_is_speaker": []}
            for ck, cg in g.groupby("clip_key"):
                spk = str(cg.speaker_slot.iloc[0]).strip()
                has_spk = spk.isdigit()
                src = raw / "video" / "speaker" / f"{sess}_{int(spk):02d}_{cg.order.iloc[0]}.mp4" if has_spk else None
                src = src if src is not None and src.exists() else Path(cg.video_path.iloc[0])
                x = load_audio(str(src))
                a = aenc(x)
                text, conf, nw = asr(x) if (asr and has_spk) else ("", np.nan, 0)
                t = tenc([text])[0]
                for r in cg.itertuples():
                    own = r.role == "speaker"
                    res["unit_id"].append(r.unit_id)
                    res["audio"].append(a if own else np.full_like(a, np.nan))
                    res["text"].append(t if own else np.full_like(t, np.nan))
                    res["audio_ctx"].append(np.full_like(a, np.nan) if own else a)
                    res["text_ctx"].append(np.full_like(t, np.nan) if own else t)
                    res["q_has_audio"].append(float(own and np.isfinite(a).all()))
                    res["q_has_text"].append(float(own and np.isfinite(t).all()))
                    res["q_asr_conf"].append(conf if own else np.nan)
                    res["q_n_words"].append(np.log1p(nw) if own else 0.0)
                    res["q_is_speaker"].append(float(own))
            np.savez(cf, **{k: np.array(v, dtype=object if k == "unit_id" else np.float32) for k, v in res.items()})
            print(f"[audio_text] werewolf session {sess}: {len(g)} units", flush=True)
        for mod in ("audio", "text", "audio_ctx", "text_ctx"):
            _split_cached(store, units, "audio_text", mod, groups)
        return

    # IEMOCAP / SEND / generic: one unit at a time, cached per sequence
    if dataset == "iemocap":
        units = units.copy()
        units["text_ctx_src"] = _ctx_previous_partner_text(units)
    groups = {s: g for s, g in units.groupby("seq_id")}
    for sid, g in groups.items():
        cf = _cache(store, "audio_text", sid)
        if cf.exists():
            continue
        res = {k: [] for k in ("unit_id", "audio", "text", "text_ctx", "q_has_audio", "q_has_text", "q_speech_sec",
                               "q_asr_conf", "q_n_words")}
        for r in g.itertuples():
            x = load_audio(r.audio_path, r.audio_start, r.audio_end) if isinstance(r.audio_path, str) else np.zeros(0, np.float32)
            a = aenc(x)
            text, conf, nw = (r.transcript, np.nan, len(str(r.transcript).split())) if isinstance(r.transcript, str) else (
                asr(x) if asr else ("", np.nan, 0))
            ctx = getattr(r, "text_ctx_src", None)
            t, tc = tenc([text or "", ctx if isinstance(ctx, str) else ""])
            res["unit_id"].append(r.unit_id)
            res["audio"].append(a)
            res["text"].append(t)
            res["text_ctx"].append(tc)
            res["q_has_audio"].append(float(np.isfinite(a).all()))
            res["q_has_text"].append(float(np.isfinite(t).all()))
            res["q_speech_sec"].append(len(x) / SR / 10.0)
            res["q_asr_conf"].append(conf)
            res["q_n_words"].append(np.log1p(nw))
        np.savez(cf, **{k: np.array(v, dtype=object if k == "unit_id" else np.float32) for k, v in res.items()})
    for mod in ("audio", "text", "text_ctx"):
        _split_cached(store, units, "audio_text", mod, groups)


def _split_cached(store, units, cache_mod, mod, groups):
    """Re-save one modality out of a multi-modality cache as its own store array (+ quality parts once)."""
    N = len(units)
    pos = pd.Series(np.arange(N), index=units.unit_id.astype(str))
    arr, qs = None, {}
    for key in groups:
        f = _cache(store, cache_mod, key)
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        idx = pos.reindex(z["unit_id"].astype(str)).to_numpy()
        ok = np.isfinite(idx)
        if mod in z.files:
            if arr is None:
                arr = np.full((N, z[mod].shape[1]), np.nan, np.float32)
            arr[idx[ok].astype(int)] = z[mod][ok]
        for k in z.files:
            if k.startswith("q_"):
                qs.setdefault(k[2:], np.zeros(N, np.float32))[idx[ok].astype(int)] = np.nan_to_num(z[k][ok])
    if arr is not None:
        store.save(mod, arr)
    (store.root / "qparts").mkdir(exist_ok=True)
    for k, v in qs.items():
        np.save(store.root / "qparts" / f"{k}.npy", v)


def extract_face(units: pd.DataFrame, store: FeatureStore, fcfg: dict, device: str):
    enc, det = FaceEncoder(fcfg["face_model"], device), FaceDetector()
    groups = {s: g for s, g in units.groupby("seq_id")}
    import cv2

    for sid, g in groups.items():
        cf = _cache(store, "face", sid)
        if cf.exists():
            continue
        res = {"unit_id": [], "face": [], "q_has_face": [], "q_face_rate": []}
        for r in g.itertuples():
            crops, n = [], 0
            if isinstance(r.video_path, str) and Path(r.video_path).exists():
                for _, fr, _ in read_frames(r.video_path, r.video_start or 0.0, r.video_end, r.face_region, fcfg["face_fps"]):
                    n += 1
                    b = det(fr)
                    if b is not None:
                        x, y, w, h = b
                        crops.append(cv2.resize(fr[y:y + h, x:x + w], (224, 224)))
                    if len(crops) >= fcfg.get("face_max_frames", 16):
                        break
            f = enc(crops) if len(crops) >= 2 else np.full(enc.dim, np.nan, np.float32)
            res["unit_id"].append(r.unit_id)
            res["face"].append(f)
            res["q_has_face"].append(float(np.isfinite(f).all()))
            res["q_face_rate"].append(len(crops) / n if n else 0.0)
        np.savez(cf, **{k: np.array(v, dtype=object if k == "unit_id" else np.float32) for k, v in res.items()})
        print(f"[face] {sid}: {len(g)} units", flush=True)
    _assemble(store, units, "face", groups)


def _trace(path: str, start: float, end: float | None, region: str | None, det: FaceDetector, redetect: int = 15):
    """Per-frame mean skin RGB (NaN when no face) and frame times."""
    ts, rgb, box = [], [], None
    for i, (t, fr, fps) in enumerate(read_frames(path, start, end, region, None)):
        if box is None or i % redetect == 0:
            b = det(fr)
            box = b if b is not None else (box if i % (4 * redetect) else None)
        if box is None:
            rgb.append([np.nan] * 3)
        else:
            x, y, w, h = skin_roi(box)
            roi = fr[y:y + h, x:x + w]
            rgb.append(roi.reshape(-1, 3).mean(0)[::-1] if roi.size else [np.nan] * 3)
        ts.append(t)
    fps = fps if ts else 25.0
    return np.array(ts), np.array(rgb, dtype=np.float64), fps


def extract_rppg(units: pd.DataFrame, store: FeatureStore, ctx_sec: float):
    det = FaceDetector()
    groups = {s: g.sort_values("order") for s, g in units.groupby("seq_id")}
    for sid, g in groups.items():
        cf = _cache(store, "rppg", sid)
        if cf.exists():
            continue
        res = {"unit_id": [], "rppg": [], "q_has_rppg": [], "q_rppg_snr": []}
        paths = g.video_path.dropna().unique()
        if len(paths) == 1 and g.video_path.notna().all() and Path(paths[0]).exists():
            # one long video: trace once, slice the causal context window [end - ctx, end)
            t, rgb, fps = _trace(paths[0], max(float(g.video_start.min()) - ctx_sec, 0.0), float(g.video_end.max()),
                                 g.face_region.iloc[0], det)
            for r in g.itertuples():
                m = (t >= r.video_end - ctx_sec) & (t < r.video_end)
                f, snr = rppg_features(rgb[m], fps)
                res["unit_id"].append(r.unit_id); res["rppg"].append(f)
                res["q_has_rppg"].append(float(np.isfinite(f).all())); res["q_rppg_snr"].append(np.nan_to_num(snr) / 10)
        else:
            # one clip per unit (Werewolf-XL): concatenate this and preceding contiguous clips within ctx_sec
            buf: list[tuple[float, float, np.ndarray, float]] = []
            for r in g.itertuples():
                # clip end in session time; a missing / broken End (release errors) -> start + traced length
                now = r.end if np.isfinite(r.end) else r.start
                if isinstance(r.video_path, str) and Path(r.video_path).exists():
                    _, rgb, fps = _trace(r.video_path, 0.0, None, r.face_region, det)
                    now = r.end if np.isfinite(r.end) else r.start + len(rgb) / fps
                    buf.append((r.start, now, rgb, fps))
                keep = [b for b in buf if b[1] > now - ctx_sec] or buf[-1:]
                buf = keep
                rgb = np.concatenate([b[2] for b in keep]) if keep else np.zeros((0, 3))
                f, snr = rppg_features(rgb, keep[-1][3] if keep else 25.0)
                res["unit_id"].append(r.unit_id); res["rppg"].append(f)
                res["q_has_rppg"].append(float(np.isfinite(f).all())); res["q_rppg_snr"].append(np.nan_to_num(snr) / 10)
        np.savez(cf, **{k: np.array(v, dtype=object if k == "unit_id" else np.float32) for k, v in res.items()})
        print(f"[rppg] {sid}: {len(g)} units", flush=True)
    _assemble(store, units, "rppg", groups)
    store.update_meta(rppg=f"POS, context {ctx_sec}s, features {RPPG_NAMES}")
