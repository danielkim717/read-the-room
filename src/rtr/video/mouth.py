"""Mouth-motion energy from frontal debate videos (for active-speaker based speaker mapping).

Video files: debate_recordings/p{pid}_{seconds}.mp4, 1920x1080, 30 fps, single frontal participant.
Video t=0 is assumed to coincide with the pair audio t=0 (lengths match to the second).
Face: OpenCV Haar cascade on a downscaled frame (re-detected every `redetect` samples, largest face).
Mouth ROI: lower part of the face box; motion = mean |ROI_t - ROI_{t-1}| on a 32x24 grayscale patch.
Also records face-detection success per sample (used later as a face-quality indicator).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..config import Paths


def video_file(paths: Paths, pid: int) -> Path | None:
    d = paths.extracted / "debate_recordings"
    for f in d.glob(f"p{pid}_*.mp4"):
        if re.fullmatch(rf"p{pid}_\d+\.mp4", f.name):
            return f
    return None


def mouth_motion(path: Path, sample_fps: float = 10.0, det_width: int = 480, redetect: int = 10):
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / sample_fps)))
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    motion, detected, prev, box = [], [], None, None
    i = s = 0
    while True:
        if not cap.grab():
            break
        if i % step:
            i += 1
            continue
        ok, frame = cap.retrieve()
        i += 1
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scale = det_width / gray.shape[1]
        found = False
        if box is None or s % redetect == 0:
            small = cv2.resize(gray, None, fx=scale, fy=scale)
            faces = cascade.detectMultiScale(small, 1.1, 5, minSize=(40, 40))
            if len(faces):
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                box = (np.array([x, y, w, h]) / scale).astype(int)
                found = True
        else:
            found = True  # tracked box reused between detections
        s += 1
        if box is None:
            motion.append(np.nan)
            detected.append(False)
            prev = None
            continue
        x, y, w, h = box
        roi = gray[y + int(0.65 * h): y + int(1.0 * h), x + int(0.25 * w): x + int(0.75 * w)]
        if roi.size == 0:
            motion.append(np.nan)
            detected.append(False)
            prev = None
            continue
        roi = cv2.resize(roi, (32, 24)).astype(np.float32)
        motion.append(np.nan if prev is None else float(np.abs(roi - prev).mean()))
        detected.append(found)
        prev = roi
    cap.release()
    return np.array(motion, dtype=np.float32), np.array(detected), step / fps


def run_mouth(paths: Paths, pids, overwrite: bool = False) -> None:
    out_dir = paths.work_dir / "video"
    out_dir.mkdir(parents=True, exist_ok=True)
    for pid in pids:
        f = video_file(paths, pid)
        out = out_dir / f"mouth_p{pid}.npz"
        if f is None or (out.exists() and not overwrite):
            continue
        print(f"[mouth] p{pid}")
        m, det, dt = mouth_motion(f)
        np.savez(out, motion=m, detected=det, dt=dt)
        print(f"    samples={len(m)} dt={dt:.3f}s face_detect_rate={det.mean():.3f}")


def load_mouth(paths: Paths, pid: int):
    f = paths.work_dir / "video" / f"mouth_p{pid}.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        return z["motion"], z["detected"], float(z["dt"])
