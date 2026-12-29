"""Natural synthetic reference anchors picked by F0 match, cloned through Chatterbox."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from autodub.audio.io import save_wav
from autodub.config import Settings
from autodub.languages import anchor_prompt_for, edge_voice_for, is_english, normalize_lang
from autodub.layering.dsp import analyze_voice_features, rms_db, trim_silence
from autodub.layering.voice import CharacterVoice

logger = logging.getLogger(__name__)

# Unshifted candidate pools spanning typical adult F0 ranges. Language-specific
# Edge voices are preferred; these English ids remain fallbacks.
_EN_CANDIDATES = [
    ("male_christopher", "en-US-ChristopherNeural", "M", 108.0),
    ("male_andrew", "en-US-AndrewNeural", "M", 122.0),
    ("male_guy", "en-US-GuyNeural", "M", 130.0),
    ("male_brian", "en-US-BrianNeural", "M", 148.0),
    ("male_eric", "en-US-EricNeural", "M", 156.0),
    ("female_jenny", "en-US-JennyNeural", "F", 188.0),
    ("female_aria", "en-US-AriaNeural", "F", 198.0),
    ("female_michelle", "en-US-MichelleNeural", "F", 210.0),
    ("female_ava", "en-US-AvaNeural", "F", 222.0),
    ("female_emma", "en-US-EmmaNeural", "F", 236.0),
]


def pick_anchor_for_character(character: CharacterVoice, anchors: dict[str, dict]) -> str:
    gender = character.gender if character.gender in {"M", "F"} else "M"
    target_f0 = float(character.f0_hz or (210.0 if gender == "F" else 128.0))
    pool = [(k, v) for k, v in anchors.items() if v.get("gender") == gender]
    if not pool:
        pool = list(anchors.items())
    if not pool:
        return ""
    pool.sort(key=lambda kv: abs(float(kv[1].get("f0_hz") or target_f0) - target_f0))
    return pool[0][0]


def build_anchors(
    anchor_dir: Path,
    settings: Settings,
    characters: list[CharacterVoice],
) -> dict[str, dict]:
    anchor_dir.mkdir(parents=True, exist_ok=True)
    target_lang = normalize_lang(settings.target_lang, default="en")
    if settings.backend == "stub" or settings.tts == "stub":
        return _stub_anchors(anchor_dir, characters, settings.sample_rate)
    anchors = _edge_anchors(anchor_dir, target_lang)
    if not anchors:
        anchors = _stub_anchors(anchor_dir, characters, settings.sample_rate)
    return anchors


def assign_character_anchors(
    characters: list[CharacterVoice],
    anchors: dict[str, dict],
    *,
    reserved_voices: set[str] | None = None,
) -> list[CharacterVoice]:
    used_in_show: set[str] = set(reserved_voices or ())
    for ch in characters:
        # A matched character always keeps its saved voice, locked or not.
        if ch.anchor_voice:
            used_in_show.add(ch.anchor_voice)
            if ch.anchor_path and Path(ch.anchor_path).exists():
                continue
            # Rebuild a missing anchor file for the saved voice when possible.
            rebuilt = next((meta for meta in anchors.values() if str(meta.get("voice") or "") == ch.anchor_voice), None)
            if rebuilt:
                ch.anchor_path = str(rebuilt["path"])
                continue
        key = pick_anchor_for_character(ch, anchors)
        # Prefer an unused voice so two characters do not share a clone prompt.
        ranked = sorted(
            anchors.items(),
            key=lambda kv: (
                0 if kv[1].get("gender") == ch.gender else 1,
                abs(float(kv[1].get("f0_hz") or 0.0) - float(ch.f0_hz or 0.0)),
            ),
        )
        for cand, meta in ranked:
            voice_id = str(meta.get("voice") or cand)
            gender_ok = (not ch.gender) or meta.get("gender") in {"", None, ch.gender}
            if gender_ok and voice_id not in used_in_show:
                key = cand
                break
        meta = anchors.get(key) or next(iter(anchors.values()))
        if ch.gender in {"M", "F"} and meta.get("gender") in {"M", "F"} and meta.get("gender") != ch.gender:
            same = next((m for m in anchors.values() if m.get("gender") == ch.gender), meta)
            meta = same
        ch.anchor_path = str(meta["path"])
        ch.anchor_voice = str(meta.get("voice") or key)
        used_in_show.add(ch.anchor_voice)
    return characters


def _stub_anchors(anchor_dir: Path, characters: list[CharacterVoice], sample_rate: int) -> dict[str, dict]:
    anchors: dict[str, dict] = {}
    profiles = characters or [
        CharacterVoice("CHAR_00", "M", "adult", 128.0),
        CharacterVoice("CHAR_01", "F", "adult", 200.0),
    ]
    sr = int(sample_rate or 44100)
    for i, ch in enumerate(profiles):
        f0 = float(ch.f0_hz or (200.0 if ch.gender == "F" else 120.0))
        dur = 1.2
        t = np.arange(int(dur * sr), dtype=np.float32) / sr
        wav = (0.18 * np.sin(2 * np.pi * f0 * t)).astype(np.float32)
        path = anchor_dir / f"{ch.character_id}.wav"
        save_wav(path, wav, sr)
        anchors[ch.character_id] = {
            "path": str(path),
            "gender": ch.gender,
            "f0_hz": f0,
            "voice": f"stub:{ch.character_id}",
            "age": ch.age,
        }
        if i > 12:
            break
    return anchors


def _edge_anchors(anchor_dir: Path, target_lang: str) -> dict[str, dict]:
    try:
        import asyncio
        import subprocess
        import sys

        import edge_tts
        import soundfile as sf
    except Exception as exc:  # noqa: BLE001
        logger.warning("Edge-TTS anchors unavailable (%s)", exc)
        return {}

    prompt = anchor_prompt_for(target_lang)
    candidates: list[tuple[str, str, str]] = []
    if is_english(target_lang):
        candidates = [(k, v, g) for k, v, g, _f0 in _EN_CANDIDATES]
    else:
        female = edge_voice_for(target_lang, gender="female")
        male = edge_voice_for(target_lang, gender="male")
        candidates = [("female_native", female, "F"), ("male_native", male, "M")]

    async def _synth(voice: str, mp3_path: str) -> None:
        comm = edge_tts.Communicate(prompt, voice=voice, rate="+0%")
        await comm.save(mp3_path)

    anchors: dict[str, dict] = {}
    for key, voice, gender in candidates:
        mp3_p = anchor_dir / f"{key}.mp3"
        wav_p = anchor_dir / f"{key}.wav"
        try:
            asyncio.run(_synth(voice, str(mp3_p)))
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3_p), "-ar", "24000", "-ac", "1", str(wav_p)],
                check=True,
                timeout=30,
            )
            wav, sr = sf.read(str(wav_p), dtype="float32")
            wav = trim_silence(wav, sr, thresh_db=-42.0, pad_s=0.05)
            feat = analyze_voice_features(wav, sr)
            f0 = float(feat.get("f0_med") or (210.0 if gender == "F" else 125.0))
            anchors[key] = {
                "path": str(wav_p),
                "gender": gender,
                "f0_hz": round(f0, 1),
                "voice": voice,
                "rms_db": round(rms_db(wav), 2),
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("Anchor %s (%s) failed: %s", key, voice, exc)
    return anchors
