"""Unified voice-identity registry (WavLM-SV embeddings), replacing ``stages/speakers.py``'s
``VoiceBank``.

``VoiceBank`` (the class this module replaces) wrote a hand-built MFCC+F0 fingerprint once per
speaker at Stage 3, cosine-matched at a hard-coded ``threshold=0.94``, and never re-checked a
match per line. This module ports the real WavLM-SV embedding + 3-branch voice-decision policy
from the deleted ``layer_pipeline`` tree's ``_shared/voice_fingerprint_gate.py``, and keeps
``VoiceBank.match()``'s cross-episode-reuse *behavior* (same-gender filter, best-cosine-above-
threshold match, re-use the matched speaker's existing reference clip) re-targeted at that new
embedding space.

RECALIBRATION CAVEAT (load-bearing, do not skip):
    ``layer_pipeline``'s ``MATCH_COS = 0.82`` was calibrated against a specific WavLM model and
    specific show audio; ``VoiceBank``'s old ``threshold=0.94`` was calibrated against a
    completely different (MFCC+F0) embedding space. *Neither number is valid here.*
    ``MATCH_COS_THRESHOLD`` below is a named, documented placeholder, not a verified constant --
    see ``Settings.voice_identity_match_cos`` in ``config.py``. A real recalibration pass against
    this repo's own shows (using :func:`embed_speaker`'s actual embedding space) is required
    before this threshold is trustworthy in production. Do not raise/lower it on intuition alone.

What this module deliberately does NOT include (left for Phase B, per the unification plan):
    ``tts_identity_gate()`` -- the post-TTS retry loop that re-embeds rendered audio and triggers
    a re-render on mismatch. That needs the TTS synthesis call sites this phase doesn't touch,
    and must be wired through the late-line timing guard (``tts/timing_guard.py``, not yet
    ported) so it cannot reintroduce the late-line regression layer_pipeline items 48/50/51 fixed.
    A ``# TODO(phase-b)`` marks the seam in ``stages/synthesize.py``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# See the module docstring's RECALIBRATION CAVEAT: this is a placeholder, not a verified number.
MATCH_COS_THRESHOLD = 0.82
LINE_MARGIN = 0.10
COLLISION_COS_THRESHOLD = 0.82

_WAVLM_MODEL_ID = "microsoft/wavlm-base-plus-sv"
_wavlm_cache: dict = {}


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    return v / (float(np.linalg.norm(v)) + 1e-9)


def cosine(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    a, b = _unit(a), _unit(b)
    if a.size != b.size or a.size == 0:
        return None
    return round(float(np.dot(a, b)), 3)


def _load_wavlm():
    if "model" in _wavlm_cache:
        return _wavlm_cache["model"], _wavlm_cache["extractor"]
    import torch
    from transformers import WavLMForXVector, Wav2Vec2FeatureExtractor

    extractor = Wav2Vec2FeatureExtractor.from_pretrained(_WAVLM_MODEL_ID)
    model = WavLMForXVector.from_pretrained(_WAVLM_MODEL_ID)
    model.eval()
    _wavlm_cache["model"] = model
    _wavlm_cache["extractor"] = extractor
    _wavlm_cache["torch"] = torch
    return model, extractor


def embed_speaker(clip: np.ndarray, sr: int) -> np.ndarray:
    """WavLM-SV speaker embedding for ``clip`` (mono float32). Requires ``torch``/``transformers``
    and network (or cached) access to ``microsoft/wavlm-base-plus-sv``.

    Raises ``RuntimeError`` with a clear message if those dependencies aren't available -- callers
    that need to run without a GPU/network should catch this and fall back explicitly, rather
    than silently getting a different, uncalibrated embedding space.
    """
    try:
        model, extractor = _load_wavlm()
        torch = _wavlm_cache["torch"]
    except ImportError as exc:  # pragma: no cover - exercised only when deps are missing
        raise RuntimeError(
            "voice_identity.embed_speaker requires torch + transformers "
            f"(microsoft/wavlm-base-plus-sv); not available here: {exc}"
        ) from exc
    mono = np.asarray(clip, dtype=np.float32).reshape(-1)
    if sr != 16000:
        try:
            import librosa

            mono = librosa.resample(mono, orig_sr=sr, target_sr=16000)
        except ImportError:
            # librosa is optional and undeclared; fall back to the same linear-interp
            # resample several other modules here use (bleed/buses/diarize).
            n_out = int(round(len(mono) * 16000 / sr))
            mono = np.interp(
                np.linspace(0.0, len(mono) - 1, n_out),
                np.arange(len(mono)),
                mono,
            ).astype(np.float32)
    inputs = extractor(mono, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs)
    return _unit(out.embeddings[0].cpu().numpy())


# --------------------------------------------------------------------------- per-line decision policy
def decide_voice_branch(
    *, fingerprint_found: bool, similarity: float | None, has_words: bool, registry_character: str | None = None
) -> dict:
    """The 3-branch per-line voice decision:

    1. The line's character already has a fingerprint in the registry -> dub in that stored voice.
    2. No fingerprint and the segment has no words (non-verbal/no text) -> keep original audio.
    3. No fingerprint but the segment has words -> clone from this character's own clean lines and
       register the new fingerprint.
    """
    if fingerprint_found:
        return {
            "branch": "1_registry_fingerprint",
            "voice": f"stored:{registry_character}",
            "reason": f"character fingerprint found in voice registry ({registry_character}, cos {similarity})",
        }
    if not has_words:
        return {
            "branch": "2_no_fingerprint_no_words_keep_original",
            "voice": "original_audio",
            "reason": "no fingerprint and no words: original audio kept exactly",
        }
    return {
        "branch": "3_no_fingerprint_words_clone_and_register",
        "voice": "clone_from_own_clean_lines",
        "reason": "no fingerprint, segment has words: clone from the character's own clean lines and register",
    }


def line_identity_check(
    line_emb: np.ndarray, own_fp: np.ndarray | None, other_fps: dict[str, np.ndarray], threshold: float = MATCH_COS_THRESHOLD
) -> dict:
    """Does a rendered/candidate line's embedding still match its own character's fingerprint?"""
    own = cosine(line_emb, own_fp)
    others = {ch: cosine(line_emb, fp) for ch, fp in other_fps.items()}
    others = {k: v for k, v in others.items() if v is not None}
    best_other = max(others, key=others.get) if others else None
    best_val = others.get(best_other) if best_other else None
    mismatch = own is not None and best_val is not None and best_val >= threshold and best_val - own >= LINE_MARGIN
    return {
        "cos_own": own,
        "best_other": best_other,
        "cos_best_other": best_val,
        "verdict": "MISMATCH" if mismatch else ("PASS" if own is not None else "not_measured"),
        "rule": f"mismatch if another character >= {threshold} and closer by >= {LINE_MARGIN}",
    }


def collisions(fingerprints: dict[str, np.ndarray], threshold: float = COLLISION_COS_THRESHOLD) -> list[dict]:
    """Pairs of registered characters whose fingerprints are suspiciously close (same-speaker risk)."""
    keys = sorted(fingerprints)
    out = []
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            c = cosine(fingerprints[a], fingerprints[b])
            if c is not None and c >= threshold:
                out.append({"a": a, "b": b, "cos": c})
    return out


def character_gender(info: dict | None = None, label: str | None = None) -> str:
    """Gender used for the fingerprint match: segment majority wins over a single stale 'gender' field."""
    info = info or {}
    for key in ("gender_segment_majority", "gender"):
        if info.get(key) in ("M", "F"):
            return info[key]
    if label and label[-1:] in ("M", "F"):
        return label[-1]
    return "U"


def stem_fingerprint(stem: np.ndarray, sr: int, segments: list[dict]) -> np.ndarray | None:
    """Character fingerprint = WavLM-SV embedding of the character's own stem speech, concatenated."""
    parts = [
        np.asarray(
            stem[max(0, int(round(float(s["start"]) * sr))) : min(len(stem), int(round(float(s["end"]) * sr)))],
            dtype=np.float32,
        )
        for s in segments
    ]
    cat = np.concatenate(parts) if parts else np.zeros(0, np.float32)
    if len(cat) <= int(0.3 * sr):
        return None
    return _unit(embed_speaker(cat, sr))


# --------------------------------------------------------------------------- registry (replaces VoiceBank)
class VoiceIdentityRegistry:
    """Cross-episode voice-identity registry: WavLM-SV fingerprint store + cosine match.

    Replaces ``stages/speakers.py``'s ``VoiceBank``. Keeps the same cross-episode-reuse
    *behavior* (same-gender filter, best-cosine-above-threshold match against stored
    fingerprints, reuse of the matched speaker's reference clip) that callers already rely on --
    just re-targeted at the WavLM-SV embedding space instead of ``VoiceBank``'s MFCC+F0 vector.
    """

    def __init__(self, root: Path, *, match_threshold: float = MATCH_COS_THRESHOLD) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self.match_threshold = match_threshold
        self.index = self._load()

    def _load(self) -> dict:
        if self.index_path.exists():
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        return {"speakers": []}

    def _save(self) -> None:
        self.index_path.write_text(json.dumps(self.index, indent=2), encoding="utf-8")

    def match(self, clip: np.ndarray, sr: int, *, gender: str | None = None) -> Path | None:
        """Best cosine match >= ``match_threshold`` among same-gender registry entries, or ``None``."""
        try:
            fingerprint = embed_speaker(clip, sr)
        except RuntimeError:
            logger.warning("voice_identity: WavLM-SV unavailable, cannot match against registry", exc_info=True)
            return None
        query_gender = (gender or "u").strip().lower()
        best_path, best_score = None, self.match_threshold
        for entry in self.index.get("speakers") or []:
            entry_gender = str(entry.get("gender") or "u").strip().lower()
            if query_gender not in {"", "u"} and entry_gender not in {"", "u"} and query_gender != entry_gender:
                continue
            stored = np.asarray(entry.get("fingerprint") or [], dtype=np.float32)
            score = cosine(fingerprint, stored)
            if score is not None and score > best_score:
                best_score = score
                best_path = self.root / entry["file"]
        return best_path if best_path and best_path.exists() else None

    def put(self, speaker: str, ref_path: Path, clip: np.ndarray, sr: int, *, gender: str | None = None) -> None:
        dest = self.root / f"{speaker}_{len(self.index.get('speakers') or []):03d}.wav"
        dest.write_bytes(Path(ref_path).read_bytes())
        try:
            fingerprint = embed_speaker(clip, sr)
        except RuntimeError:
            logger.warning("voice_identity: WavLM-SV unavailable, storing registry entry without a fingerprint", exc_info=True)
            fingerprint = np.zeros(0, dtype=np.float32)
        speakers = list(self.index.get("speakers") or [])
        speakers.append(
            {
                "speaker": speaker,
                "file": dest.name,
                "gender": gender or "u",
                "fingerprint": fingerprint.tolist(),
            }
        )
        self.index["speakers"] = speakers
        self._save()

    def fingerprints(self) -> dict[str, np.ndarray]:
        """All registered fingerprints, keyed by speaker id, for collision/identity checks."""
        out = {}
        for entry in self.index.get("speakers") or []:
            vp = entry.get("fingerprint")
            if vp:
                out[entry["speaker"]] = _unit(np.asarray(vp, dtype=np.float32))
        return out
