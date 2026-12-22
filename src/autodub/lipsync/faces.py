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


def select_speaking_face(
    tracks: list[FaceTrack],
    *,
    min_face_px: int = 80,
    min_motion: float = 1e-5,
) -> FaceBox | None:
    """Pick the face with the highest mouth-motion variance among clear frontal faces."""
    scored: list[tuple[float, FaceBox]] = []
    for track in tracks:
        box = track.median_box
        if box is None:
            continue
        if not is_clear_frontal_face(box, min_face_px=min_face_px):
            continue
        motion = mouth_motion_variance(track.mouth_series) or box.mouth_motion
        scored.append((motion, box))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    best_motion, best = scored[0]
    if len(scored) > 1 and best_motion < min_motion:
        return None
    if best_motion < min_motion and len(scored) == 1:
        # Single clear face in a dialogue window is treated as the speaker.
        return best
    return best


def detect_faces_bgr(frame: np.ndarray, min_face_px: int = 80) -> list[FaceBox]:
    """Detect near-frontal faces. Uses OpenCV Haar when available."""
    try:
        import cv2
    except Exception:
        return []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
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


def analyze_window_faces(
    video_path: Path,
    start: float,
    end: float,
    fps: float,
    *,
    min_face_px: int = 80,
    stub_faces: list[FaceTrack] | None = None,
) -> tuple[FaceBox | None, list[FaceTrack]]:
    if stub_faces is not None:
        return select_speaking_face(stub_faces, min_face_px=min_face_px), stub_faces
    try:
        import cv2
    except Exception:
        return None, []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None, []
    start_f = int(round(start * fps))
    end_f = max(start_f + 1, int(round(end * fps)))
    frames_faces: list[list[FaceBox]] = []
    mouth_by_index: list[list[float]] = []
    for frame_idx in range(start_f, end_f):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            break
        faces = detect_faces_bgr(frame, min_face_px=min_face_px)
        frames_faces.append(faces)
        mouth_by_index.append([mouth_region_energy(frame, f) for f in faces])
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
    return select_speaking_face(tracks, min_face_px=min_face_px), tracks
