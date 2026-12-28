"""Optional face-gender voter: who is on screen while a speaker talks.

Uses InsightFace when installed (it reports a gender per detected face). The vote
only counts frames where exactly one face is visible, because with several faces
on screen there is no way to know which one is speaking. Abstains when unavailable.
"""

from __future__ import annotations

import logging
from typing import Callable

from autodub.audio.diarize import GENDER_FEMALE, GENDER_MALE
from autodub.audio.speaker_evidence import Vote

logger = logging.getLogger(__name__)

# faces_at(time_s) -> list of "male"/"female" for each face in the frame at that time
FaceProbe = Callable[[float], list]


def _video_start_time(video_path) -> float:
    try:
        from autodub.audio.ffmpeg import probe_av_timing

        return float(probe_av_timing(video_path).get("video_start") or 0.0)
    except Exception:  # noqa: BLE001 - seeking still works at t when probing fails
        return 0.0


class _FaceProbe:
    """Holds the OpenCV capture so it is always released after voting."""

    def __init__(self, video_path, app, *, max_width: int = 640) -> None:
        self._cv2 = None
        self._app = app
        self._max_width = max_width
        self._start_time = 0.0
        self._cap = None
        import cv2

        self._cv2 = cv2
        self._start_time = _video_start_time(video_path)
        self._cap = cv2.VideoCapture(str(video_path))

    @property
    def opened(self) -> bool:
        return bool(self._cap is not None and self._cap.isOpened())

    def __call__(self, t: float) -> list:
        if self._cap is None or not self._cap.isOpened():
            return []
        # Dialogue times sit on the extracted-audio timeline. A non-zero video
        # start_time shifts container PTS, so seek with that offset when present.
        seek_s = float(t) + float(self._start_time or 0.0)
        self._cap.set(self._cv2.CAP_PROP_POS_MSEC, seek_s * 1000.0)
        ok, frame = self._cap.read()
        if not ok:
            return []
        h, w = frame.shape[:2]
        if w > self._max_width:
            frame = self._cv2.resize(frame, (self._max_width, int(h * self._max_width / w)))
        return ["male" if int(getattr(f, "gender", 1)) == 1 else "female" for f in self._app.get(frame)]

    def close(self) -> None:
        cap = getattr(self, "_cap", None)
        self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:  # noqa: BLE001
                pass

    def __del__(self) -> None:
        self.close()


def load_insightface_probe(video_path, *, max_width: int = 640) -> FaceProbe | None:
    try:
        import cv2
        from insightface.app import FaceAnalysis
    except Exception as exc:  # noqa: BLE001
        logger.info("Face gender voter off (%s)", exc)
        return None
    try:
        app = FaceAnalysis(allowed_modules=["detection", "genderage"])
        app.prepare(ctx_id=0, det_size=(320, 320))
    except Exception as exc:  # noqa: BLE001
        logger.info("Face gender voter off (%s)", exc)
        return None
    probe = None
    try:
        probe = _FaceProbe(video_path, app, max_width=max_width)
        if not probe.opened:
            probe.close()
            return None
        return probe
    except Exception as exc:  # noqa: BLE001
        logger.info("Face gender voter off (%s)", exc)
        if probe is not None:
            probe.close()
        return None


def make_face_voter(probe: FaceProbe, *, samples_per_speaker: int = 12, max_weight: float = 1.5, min_frames: int = 3):
    def voter(speaker, segs, mono, sr):
        longest = sorted(segs, key=lambda s: s.duration, reverse=True)[:samples_per_speaker]
        male = female = 0
        for seg in longest:
            faces = probe((seg.start + seg.end) / 2.0)
            if len(faces) == 1:
                male += faces[0] == "male"
                female += faces[0] == "female"
        seen = male + female
        if seen < min_frames:
            return None
        gender = GENDER_MALE if male > female else GENDER_FEMALE
        share = max(male, female) / float(seen)
        if share < 0.7:
            return None
        return Vote("face", gender, round(max_weight * (share - 0.5) * 2.0, 3), f"{max(male, female)}/{seen} single-face frames")

    voter.close = getattr(probe, "close", lambda: None)  # type: ignore[attr-defined]
    return voter
