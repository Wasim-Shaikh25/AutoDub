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
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    def faces_at(t: float) -> list:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            return []
        h, w = frame.shape[:2]
        if w > max_width:
            frame = cv2.resize(frame, (max_width, int(h * max_width / w)))
        return ["male" if int(getattr(f, "gender", 1)) == 1 else "female" for f in app.get(frame)]

    return faces_at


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

    return voter
