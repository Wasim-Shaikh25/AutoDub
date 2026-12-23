"""Selective face gating and active-speaker targeting for lip-sync."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class FaceBox:
    x: int
    y: int
    w: int
    h: int
    frontal: float = 1.0
    mouth_motion: float = 0.0
    track_id: int = 0

    @property
    def size(self) -> int:
        return min(self.w, self.h)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h

    def iou(self, other: "FaceBox") -> float:
        ax2, ay2 = self.x + self.w, self.y + self.h
        bx2, by2 = other.x + other.w, other.y + other.h
        ix1, iy1 = max(self.x, other.x), max(self.y, other.y)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        union = self.w * self.h + other.w * other.h - inter
        return inter / union if union else 0.0


@dataclass
class FaceTrack:
    track_id: int
    boxes: list[FaceBox] = field(default_factory=list)
    mouth_series: list[float] = field(default_factory=list)

    @property
    def median_box(self) -> FaceBox | None:
        if not self.boxes:
            return None
        xs = [b.x for b in self.boxes]
        ys = [b.y for b in self.boxes]
        ws = [b.w for b in self.boxes]
        hs = [b.h for b in self.boxes]
        frontal = float(np.median([b.frontal for b in self.boxes]))
        return FaceBox(
            int(np.median(xs)),
            int(np.median(ys)),
            int(np.median(ws)),
            int(np.median(hs)),
            frontal=frontal,
            mouth_motion=mouth_motion_variance(self.mouth_series),
            track_id=self.track_id,
        )


def mouth_motion_variance(series: list[float]) -> float:
    if len(series) < 2:
        return 0.0
    arr = np.asarray(series, dtype=np.float32)
    return float(np.var(arr))


def is_clear_frontal_face(face: FaceBox, min_face_px: int = 80, min_frontal: float = 0.55) -> bool:
    if face.size < min_face_px:
        return False
    if face.frontal < min_frontal:
        return False
    aspect = face.w / max(face.h, 1)
    return 0.55 <= aspect <= 1.45


def _is_flat(series: list[float] | np.ndarray, eps: float = 1e-8) -> bool:
    arr = np.asarray(series, dtype=np.float64)
    if arr.size < 3:
        return True
    scale = max(1.0, float(np.max(np.abs(arr))))
    return float(np.std(arr)) <= eps * scale


def vocal_envelope_for_window(vocals_wav: Path, start: float, end: float, n_frames: int) -> list[float]:
    """Frame-aligned RMS energy envelope of the original vocal track over [start, end].

    Returns one RMS value per video frame (``n_frames`` values). Returns ``[]`` when the
    file is missing/unreadable or the window is empty.
    """
    if n_frames <= 0 or end <= start:
        return []
    vocals_wav = Path(vocals_wav)
    if not vocals_wav.exists():
        return []
    try:
        import soundfile as sf

        info = sf.info(str(vocals_wav))
        sr = int(info.samplerate)
        s0 = max(0, int(round(start * sr)))
        s1 = max(s0, min(int(info.frames), int(round(end * sr))))
        if s1 <= s0:
            return []
        audio, _ = sf.read(str(vocals_wav), start=s0, stop=s1, always_2d=True, dtype="float32")
    except Exception:
        return []
    mono = audio.mean(axis=1).astype(np.float64)
    if mono.size == 0:
        return []
    edges = np.linspace(0, mono.size, n_frames + 1).astype(int)
    env: list[float] = []
    for i in range(n_frames):
        a, b = int(edges[i]), int(edges[i + 1])
        if b <= a:
            # Very short window: fall back to the nearest sample.
            idx = min(mono.size - 1, a)
            env.append(float(abs(mono[idx])))
            continue
        chunk = mono[a:b]
        env.append(float(np.sqrt(np.mean(np.square(chunk)))))
    return env


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or b.size < 3:
        return 0.0
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt(np.sum(a * a)) * np.sqrt(np.sum(b * b)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(a * b) / denom)


def av_sync_correlation(mouth_series: list[float], vocal_envelope: list[float], max_lag: int = 2) -> float:
    """Peak normalized Pearson cross-correlation between mouth motion and vocal envelope.

    Searches lags in [-max_lag, +max_lag] frames. Returns 0.0 if either series is flat or
    too short. If the two series have different lengths, the envelope is resampled onto the
    mouth series timeline.
    """
    mouth = np.asarray(mouth_series, dtype=np.float64)
    env = np.asarray(vocal_envelope, dtype=np.float64)
    if mouth.size < 3 or env.size < 3:
        return 0.0
    if _is_flat(mouth) or _is_flat(env):
        return 0.0
    if env.size != mouth.size:
        env = np.interp(
            np.linspace(0.0, 1.0, mouth.size),
            np.linspace(0.0, 1.0, env.size),
            env,
        )
    n = mouth.size
    best = -1.0
    for lag in range(-max_lag, max_lag + 1):
        if lag > 0:
            a, b = mouth[lag:], env[: n - lag]
        elif lag < 0:
            a, b = mouth[: n + lag], env[-lag:]
        else:
            a, b = mouth, env
        best = max(best, _pearson(a, b))
    return float(best)


def select_speaking_face(
    tracks: list[FaceTrack],
    *,
    min_face_px: int = 80,
    min_motion: float = 1e-5,
    vocal_envelope: list[float] | None = None,
    min_av_sync: float = 0.25,
) -> FaceBox | None:
    """Pick the active speaking face among clear frontal faces.

    Without a vocal envelope: the clear frontal face with the highest mouth-motion variance.
    With a (non-flat) original-vocal envelope: only faces whose mouth motion correlates with
    the original voice (``av_sync_correlation >= min_av_sync``) are eligible, ranked by
    correlation x motion. If lips move but not in sync with the original voice (e.g. a
    narrator/voiceover over a montage of actors mouthing different words), returns ``None``
    so lip-sync skips the shot.
    """
    scored: list[tuple[float, FaceTrack, FaceBox]] = []
    for track in tracks:
        box = track.median_box
        if box is None:
            continue
        if not is_clear_frontal_face(box, min_face_px=min_face_px):
            continue
        motion = mouth_motion_variance(track.mouth_series) or box.mouth_motion
        scored.append((motion, track, box))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    best_motion = scored[0][0]
    if best_motion < min_motion:
        # Skip silent/closed-mouth faces (narration, voiceover, inner monologue, reaction shots).
        return None

    use_av = vocal_envelope is not None and not _is_flat(vocal_envelope)
    if not use_av:
        return scored[0][2]

    synced: list[tuple[float, float, FaceBox]] = []
    for motion, track, box in scored:
        if motion < min_motion:
            continue
        corr = av_sync_correlation(track.mouth_series, list(vocal_envelope or []))
        if corr >= min_av_sync:
            synced.append((corr * motion, corr, box))
    if not synced:
        # Lips moving but out of sync with the original voice: montage / narration over scene.
        return None
    synced.sort(key=lambda item: item[0], reverse=True)
    return synced[0][2]


_CASCADE = None


def _haar_cascade():
    global _CASCADE
    if _CASCADE is not None:
        return _CASCADE
    try:
        import cv2
    except Exception:
        return None
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(cascade_path))
    _CASCADE = None if cascade.empty() else cascade
    return _CASCADE


def detect_faces_bgr(frame: np.ndarray, min_face_px: int = 80) -> list[FaceBox]:
    """Detect near-frontal faces. Uses OpenCV Haar when available."""
    try:
        import cv2
    except Exception:
        return []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    cascade = _haar_cascade()
    if cascade is None:
        return []
    found = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_face_px, min_face_px))
    faces: list[FaceBox] = []
    for i, (x, y, w, h) in enumerate(found):
        faces.append(FaceBox(int(x), int(y), int(w), int(h), frontal=0.9, track_id=i))
    return faces


def mouth_region_energy(frame: np.ndarray, face: FaceBox) -> float:
    h, w = frame.shape[:2]
    x1 = max(0, face.x)
    y1 = max(0, face.y + int(face.h * 0.55))
    x2 = min(w, face.x + face.w)
    y2 = min(h, face.y + face.h)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    gray = crop.mean(axis=2) if crop.ndim == 3 else crop
    return float(np.std(gray))


def associate_tracks(frames_faces: list[list[FaceBox]], iou_thresh: float = 0.3) -> list[FaceTrack]:
    tracks: list[FaceTrack] = []
    next_id = 0
    for faces in frames_faces:
        used = set()
        for face in faces:
            best_i = -1
            best_iou = iou_thresh
            for i, track in enumerate(tracks):
                if i in used or not track.boxes:
                    continue
                iou = face.iou(track.boxes[-1])
                if iou > best_iou:
                    best_iou = iou
                    best_i = i
            if best_i >= 0:
                face.track_id = tracks[best_i].track_id
                tracks[best_i].boxes.append(face)
                used.add(best_i)
            else:
                face.track_id = next_id
                tracks.append(FaceTrack(track_id=next_id, boxes=[face]))
                next_id += 1
    return tracks


def _cuda_available() -> bool:
    try:
        import cv2

        return bool(getattr(cv2, "cuda", None) and cv2.cuda.getCudaEnabledDeviceCount() > 0)
    except Exception:
        return False


def _downscale_frame(frame: np.ndarray, max_width: int, use_gpu: bool) -> tuple[np.ndarray, float]:
    h, w = frame.shape[:2]
    if max_width <= 0 or w <= max_width:
        return frame, 1.0
    scale = max_width / float(w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    try:
        import cv2
    except Exception:
        return frame, 1.0
    if use_gpu and _cuda_available():
        try:
            gpu = cv2.cuda_GpuMat()
            gpu.upload(frame)
            resized = cv2.cuda.resize(gpu, (new_w, new_h))
            return resized.download(), scale
        except Exception:
            pass
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA), scale


def _scale_box(face: FaceBox, scale: float) -> FaceBox:
    if scale == 1.0 or scale <= 0:
        return face
    inv = 1.0 / scale
    return FaceBox(
        int(round(face.x * inv)),
        int(round(face.y * inv)),
        int(round(face.w * inv)),
        int(round(face.h * inv)),
        frontal=face.frontal,
        mouth_motion=face.mouth_motion,
        track_id=face.track_id,
    )


def analyze_window_faces(
    video_path: Path,
    start: float,
    end: float,
    fps: float,
    *,
    min_face_px: int = 80,
    stub_faces: list[FaceTrack] | None = None,
    vocals_wav: Path | None = None,
    min_av_sync: float = 0.25,
    sample_fps: float = 5.0,
    max_width: int = 480,
    use_gpu: bool = True,
) -> tuple[FaceBox | None, list[FaceTrack]]:
    if stub_faces is not None:
        n = max((len(t.mouth_series) for t in stub_faces), default=0)
        env = vocal_envelope_for_window(vocals_wav, start, end, n) if vocals_wav else None
        return select_speaking_face(stub_faces, min_face_px=min_face_px, vocal_envelope=env, min_av_sync=min_av_sync), stub_faces
    try:
        import cv2
    except Exception:
        return None, []
    # Each call owns its capture so parallel window workers never share decoder state.
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None, []
    start_f = int(round(start * fps))
    end_f = max(start_f + 1, int(round(end * fps)))
    stride = 1
    if sample_fps and fps > 0:
        stride = max(1, int(round(float(fps) / float(sample_fps))))
    frames_faces: list[list[FaceBox]] = []
    mouth_by_index: list[list[float]] = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    frame_idx = start_f
    scale = 1.0
    scaled_min_face = min_face_px
    while frame_idx < end_f:
        ok, frame = cap.read()
        if not ok:
            break
        if (frame_idx - start_f) % stride != 0:
            frame_idx += 1
            continue
        small, scale = _downscale_frame(frame, max_width=max_width, use_gpu=use_gpu)
        scaled_min_face = max(16, int(round(min_face_px * scale)))
        faces_small = detect_faces_bgr(small, min_face_px=scaled_min_face)
        energies = [mouth_region_energy(small, f) for f in faces_small]
        faces = [_scale_box(f, scale) for f in faces_small]
        frames_faces.append(faces)
        mouth_by_index.append(energies)
        frame_idx += 1
    cap.release()
    tracks = associate_tracks(frames_faces)
    # Rebuild mouth series per track from associated boxes.
    for track in tracks:
        series: list[float] = []
        for faces, energies in zip(frames_faces, mouth_by_index):
            for face, energy in zip(faces, energies):
                if face.track_id == track.track_id:
                    series.append(energy)
                    break
        track.mouth_series = series
        if track.boxes:
            track.boxes[-1].mouth_motion = mouth_motion_variance(series)
            # Keep the median box in original-frame pixels for MuseTalk.
            median = track.median_box
            if median is not None:
                track.boxes[-1] = median
    env = None
    if vocals_wav is not None:
        env = vocal_envelope_for_window(vocals_wav, start, end, len(frames_faces))
    speaking = select_speaking_face(tracks, min_face_px=min_face_px, vocal_envelope=env, min_av_sync=min_av_sync)
    return speaking, tracks


def analyze_windows_parallel(
    video_path: Path,
    windows: list[tuple[float, float]],
    fps: float,
    *,
    min_face_px: int = 80,
    vocals_wav: Path | None = None,
    min_av_sync: float = 0.25,
    sample_fps: float = 5.0,
    max_width: int = 480,
    workers: int = 4,
    use_gpu: bool = True,
) -> list[tuple[FaceBox | None, list[FaceTrack]]]:
    """Gate many windows concurrently. Each worker opens an isolated VideoCapture."""
    if not windows:
        return []
    workers = max(1, int(workers))
    if workers == 1 or len(windows) == 1:
        return [
            analyze_window_faces(
                video_path,
                start,
                end,
                fps,
                min_face_px=min_face_px,
                vocals_wav=vocals_wav,
                min_av_sync=min_av_sync,
                sample_fps=sample_fps,
                max_width=max_width,
                use_gpu=use_gpu,
            )
            for start, end in windows
        ]

    from concurrent.futures import ThreadPoolExecutor, as_completed

    results: list[tuple[FaceBox | None, list[FaceTrack]] | None] = [None] * len(windows)

    def _run(index: int, start: float, end: float):
        return index, analyze_window_faces(
            video_path,
            start,
            end,
            fps,
            min_face_px=min_face_px,
            vocals_wav=vocals_wav,
            min_av_sync=min_av_sync,
            sample_fps=sample_fps,
            max_width=max_width,
            use_gpu=use_gpu,
        )

    with ThreadPoolExecutor(max_workers=min(workers, len(windows))) as pool:
        futures = [pool.submit(_run, i, start, end) for i, (start, end) in enumerate(windows)]
        for fut in as_completed(futures):
            index, payload = fut.result()
            results[index] = payload
    return [item if item is not None else (None, []) for item in results]
