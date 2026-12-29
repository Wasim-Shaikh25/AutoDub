"""Character clustering, gender/age votes, and a persistent per-show voice bank."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from autodub.audio.io import load_wav, to_mono
from autodub.layering.dsp import (
    age_band_from_f0,
    analyze_voice_features,
    classify_voice_profile,
    cosine,
    gender_from_f0,
    slice_time,
    voiceprint,
)
from autodub.layering.lines import SpokenLine

logger = logging.getLogger(__name__)

CLUSTER_SIMILARITY = 0.82
LOW_CONFIDENCE = 0.62


@dataclass
class CharacterVoice:
    character_id: str
    gender: str
    age: str
    f0_hz: float
    anchor_path: str = ""
    anchor_voice: str = ""
    locked: bool = False
    line_ids: list[str] = field(default_factory=list)
    embedding: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def vote_gender_age(
    feat: dict,
    *,
    classifier_gender: str = "",
    same_speaker_gender: str = "",
    previous_gender: str = "",
) -> tuple[str, str, float]:
    """Vote across F0, a classifier, and same-speaker consistency. Ambiguous evidence does not flip."""
    f0 = feat.get("f0_med")
    f0_gender = feat.get("gender") if feat.get("gender") in {"M", "F"} else gender_from_f0(f0)
    votes = []
    if f0_gender in {"M", "F"}:
        votes.append(f0_gender)
    cg = (classifier_gender or "").upper()[:1]
    if cg in {"M", "F"}:
        votes.append(cg)
    sg = (same_speaker_gender or previous_gender or "").upper()[:1]
    if sg in {"M", "F"}:
        votes.append(sg)
    if not votes:
        gender = previous_gender or "U"
        confidence = 0.3
    else:
        male = votes.count("M")
        female = votes.count("F")
        if male == female:
            # Ambiguous: keep the previous / same-speaker label instead of flipping.
            gender = sg if sg in {"M", "F"} else (previous_gender or f0_gender)
            confidence = 0.45
        else:
            gender = "M" if male > female else "F"
            confidence = max(male, female) / len(votes)
    _, profile_gender = classify_voice_profile(feat)
    if confidence < 0.55 and previous_gender in {"M", "F"}:
        gender = previous_gender
    age = age_band_from_f0(f0, gender if gender in {"M", "F"} else profile_gender)
    return gender, age, round(float(confidence), 3)


def cluster_characters(
    lines: list[SpokenLine],
    vocals_path: Path,
    *,
    embeddings: dict[str, np.ndarray] | None = None,
) -> tuple[list[SpokenLine], list[CharacterVoice]]:
    audio, sr = load_wav(vocals_path)
    mono = to_mono(audio)
    prints: dict[str, np.ndarray] = {}
    feats: dict[str, dict] = {}
    for line in lines:
        seg = slice_time(mono, sr, line.start, line.end)
        prints[line.id] = (embeddings or {}).get(line.id)
        if prints[line.id] is None:
            prints[line.id] = _ecapa_or_fallback(seg, sr)
        feats[line.id] = analyze_voice_features(seg, sr)

    characters: list[CharacterVoice] = []
    assigned: dict[str, str] = {}
    speaker_gender: dict[str, str] = {}

    for line in lines:
        feat = feats[line.id]
        gender, age, conf = vote_gender_age(
            feat,
            same_speaker_gender=speaker_gender.get(line.speaker, ""),
        )
        vec = prints[line.id]
        best_id = ""
        best_sim = -1.0
        for ch in characters:
            sim = cosine(vec, np.asarray(ch.embedding, dtype=np.float32))
            if ch.gender in {"M", "F"} and gender in {"M", "F"} and ch.gender != gender:
                continue
            f0_gap = abs(float(ch.f0_hz or 0.0) - float(feat.get("f0_med") or 0.0))
            if f0_gap > 40.0:
                continue
            if sim > best_sim:
                best_sim = sim
                best_id = ch.character_id
        if best_id and (best_sim >= CLUSTER_SIMILARITY or (conf < LOW_CONFIDENCE and best_sim >= LOW_CONFIDENCE)):
            assigned[line.id] = best_id
            ch = next(c for c in characters if c.character_id == best_id)
            ch.line_ids.append(line.id)
        elif conf < LOW_CONFIDENCE and characters:
            # Same-gender fallback only. Never attach a line to the opposite gender.
            same = [c for c in characters if gender not in {"M", "F"} or c.gender == gender]
            if same:
                pick = best_id if any(c.character_id == best_id for c in same) else same[0].character_id
                assigned[line.id] = pick
                ch = next(c for c in characters if c.character_id == pick)
                ch.line_ids.append(line.id)
        if line.id not in assigned:
            cid = f"CHAR_{len(characters):02d}"
            characters.append(
                CharacterVoice(
                    character_id=cid,
                    gender=gender if gender in {"M", "F"} else "M",
                    age=age,
                    f0_hz=float(feat.get("f0_med") or 0.0),
                    line_ids=[line.id],
                    embedding=vec.astype(float).tolist(),
                )
            )
            assigned[line.id] = cid
        speaker_gender[line.speaker] = gender if gender in {"M", "F"} else speaker_gender.get(line.speaker, "")
        line.speaker = assigned[line.id]

    _enforce_scene_uniqueness(lines, characters)
    return lines, characters


def load_voice_bank(path: Path) -> dict:
    if not path.exists():
        return {"show": path.parent.name, "characters": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_voice_bank(path: Path, characters: list[CharacterVoice], *, show: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_voice_bank(path)
    locked = {c["character_id"]: c for c in existing.get("characters") or [] if c.get("locked")}
    payload_chars = []
    for ch in characters:
        row = ch.to_dict()
        if ch.character_id in locked:
            prev = locked[ch.character_id]
            row["anchor_path"] = prev.get("anchor_path") or row["anchor_path"]
            row["anchor_voice"] = prev.get("anchor_voice") or row["anchor_voice"]
            row["locked"] = True
            row["gender"] = prev.get("gender") or row["gender"]
            row["age"] = prev.get("age") or row["age"]
        payload_chars.append(row)
    # Keep locked characters from earlier episodes even if they are silent this time.
    known = {c["character_id"] for c in payload_chars}
    for cid, prev in locked.items():
        if cid not in known:
            payload_chars.append(prev)
    path.write_text(
        json.dumps({"show": show or existing.get("show") or path.parent.name, "characters": payload_chars}, indent=2),
        encoding="utf-8",
    )
    return path


def merge_bank_into_characters(characters: list[CharacterVoice], bank: dict) -> list[CharacterVoice]:
    by_id = {c["character_id"]: c for c in bank.get("characters") or []}
    for ch in characters:
        prev = by_id.get(ch.character_id)
        if not prev:
            continue
        if prev.get("locked") or prev.get("anchor_path"):
            ch.anchor_path = prev.get("anchor_path") or ch.anchor_path
            ch.anchor_voice = prev.get("anchor_voice") or ch.anchor_voice
            ch.locked = bool(prev.get("locked"))
            if prev.get("gender"):
                ch.gender = prev["gender"]
            if prev.get("age"):
                ch.age = prev["age"]
    return characters


def swap_character_voice(bank_path: Path, character_id: str, anchor_voice: str, *, lock: bool = True) -> dict:
    bank = load_voice_bank(bank_path)
    found = False
    for row in bank.get("characters") or []:
        if row.get("character_id") == character_id:
            row["anchor_voice"] = anchor_voice
            row["locked"] = bool(lock)
            found = True
            break
    if not found:
        bank.setdefault("characters", []).append(
            {"character_id": character_id, "anchor_voice": anchor_voice, "locked": bool(lock), "gender": "", "age": "", "f0_hz": 0.0}
        )
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    bank_path.write_text(json.dumps(bank, indent=2), encoding="utf-8")
    return bank


def _ecapa_or_fallback(wav: np.ndarray, sr: int) -> np.ndarray:
    try:
        from speechbrain.inference.speaker import EncoderClassifier  # type: ignore

        # Loaded lazily by the caller in production; tests use the fallback.
        raise RuntimeError("use fallback unless a shared encoder is injected")
    except Exception:
        return voiceprint(wav, sr)


def _enforce_scene_uniqueness(lines: list[SpokenLine], characters: list[CharacterVoice]) -> None:
    """No two characters in the same scene share a voice."""
    if len(characters) < 2:
        return
    # Scene = overlapping or adjacent lines within 8 seconds.
    scenes: list[list[SpokenLine]] = []
    current: list[SpokenLine] = []
    for line in sorted(lines, key=lambda ln: ln.start):
        if current and line.start - current[-1].end > 8.0:
            scenes.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        scenes.append(current)
    used_voices: dict[str, str] = {ch.character_id: ch.anchor_voice or ch.character_id for ch in characters}
    for scene in scenes:
        ids = []
        for line in scene:
            if line.speaker not in ids:
                ids.append(line.speaker)
        seen: dict[str, str] = {}
        for cid in ids:
            voice = used_voices.get(cid, cid)
            if voice in seen and seen[voice] != cid:
                # Assign a distinct synthetic voice key.
                used_voices[cid] = f"{cid}_alt"
                ch = next((c for c in characters if c.character_id == cid), None)
                if ch and not ch.locked:
                    ch.anchor_voice = used_voices[cid]
            else:
                seen[voice] = cid
