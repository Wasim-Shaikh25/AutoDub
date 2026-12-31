"""Shared dataclasses for dialogue, jobs, and reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


STAGE_NAMES = {
    1: "extract_separate",
    2: "transcribe_diarize",
    3: "speaker_refs",
    4: "translate",
    5: "synthesize_sync",
    6: "assemble_mux",
}

LAYER_FOREGROUND = "foreground"
LAYER_BACKGROUND_SPEECH = "background_speech"
LAYER_AMBIENT_BED = "ambient_bed"
DUBBED_LAYERS = {LAYER_FOREGROUND, LAYER_BACKGROUND_SPEECH}


@dataclass
class DialogueSegment:
    id: str
    start: float
    end: float
    text: str
    speaker: str = "SPEAKER_00"
    translated: str = ""
    original_translated: str = ""
    rewrite_count: int = 0
    emotion: str = "neutral"
    emotion_intensity: float = 0.4
    layer: str = LAYER_FOREGROUND
    role: str = LAYER_FOREGROUND
    rms: float = 0.0
    rms_db: float = 0.0
    snr_db: float = 0.0
    original_db: float = 0.0
    target_db: float = 0.0
    no_speech_prob: float = 0.0
    avg_logprob: float = 0.0
    compression_ratio: float = 0.0
    words: list[dict[str, Any]] = field(default_factory=list)
    gender: str = "unknown"
    median_f0_hz: float = 0.0
    age_group: str = "unknown"
    # Unification plan section 1.2's nonverbal-skip guard field (discovery/nonverbal.py,
    # ISSUES.md item 56). Always False today -- discovery/nonverbal.classify() is an inert
    # pass-through pending ISSUE-56, so nothing sets this True yet; stages/translate.py already
    # checks it so the guard is real, wired code the moment ISSUE-56 lands a real classifier.
    is_nonverbal: bool = False

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def is_foreground(self) -> bool:
        return (self.layer or LAYER_FOREGROUND) == LAYER_FOREGROUND

    @property
    def is_background_speech(self) -> bool:
        return self.layer == LAYER_BACKGROUND_SPEECH

    @property
    def is_ambient_bed(self) -> bool:
        return self.layer == LAYER_AMBIENT_BED

    @property
    def is_dubbed(self) -> bool:
        return (self.layer or LAYER_FOREGROUND) in DUBBED_LAYERS

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["role"] = self.layer or self.role or LAYER_FOREGROUND
        payload["layer"] = self.layer or LAYER_FOREGROUND
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DialogueSegment":
        known = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        layer = str(known.get("layer") or data.get("role") or LAYER_FOREGROUND)
        if layer == "background":
            layer = LAYER_AMBIENT_BED
        if layer not in {LAYER_FOREGROUND, LAYER_BACKGROUND_SPEECH, LAYER_AMBIENT_BED}:
            layer = LAYER_FOREGROUND
        known["layer"] = layer
        known["role"] = layer
        gender = str(known.get("gender") or data.get("gender") or "unknown").strip().lower()
        if gender not in {"male", "female", "child", "unknown"}:
            gender = "unknown"
        known["gender"] = gender
        age = str(known.get("age_group") or "unknown").strip().lower()
        if age not in {"child", "teen", "young_adult", "adult", "senior", "unknown"}:
            age = "unknown"
        known["age_group"] = age
        try:
            known["median_f0_hz"] = float(known.get("median_f0_hz") or data.get("median_f0_hz") or 0.0)
        except (TypeError, ValueError):
            known["median_f0_hz"] = 0.0
        return cls(**known)


@dataclass
class SyncDecision:
    segment_id: str
    speaker: str
    original_start: float
    original_end: float
    original_duration: float
    tts_duration: float
    placed_start: float
    placed_end: float
    target_duration: float
    stretch_ratio: float
    speed_factor: float
    rewrite_count: int
    borrowed_before: float
    borrowed_after: float
    sync_mode: str
    status: str
    emotion: str = "neutral"
    emotion_intensity: float = 0.4
    original_text: str = ""
    rewritten_text: str = ""
    raw_duration: float = 0.0
    layer: str = LAYER_FOREGROUND
    role: str = LAYER_FOREGROUND
    original_db: float = 0.0
    target_db: float = 0.0
    rewrite_attempts: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    fps: float = 0.0
    start_frame: int | None = None
    end_frame: int | None = None
    original_frames: int = 0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["role"] = self.layer or self.role
        payload["layer"] = self.layer or LAYER_FOREGROUND
        return payload


JobStatus = Literal["queued", "running", "completed", "failed"]


@dataclass
class JobRecord:
    id: str
    video_path: str
    output_dir: str
    status: JobStatus = "queued"
    stage: int = 0
    stage_name: str = ""
    progress: float = 0.0
    message: str = ""
    error: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0
    config: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    logs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
