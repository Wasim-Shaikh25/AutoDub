from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from autodub.layering.compare import compare_episode
from autodub.layering.show_dataset import (
    MATCH_THRESHOLD,
    ShowDataset,
    apply_glossary,
    crosscheck_against_archive,
    glossary_consistency_flags,
    match_characters_to_registry,
    register_new_characters,
    upsert_glossary_terms,
)
from autodub.layering.voice import CharacterVoice


def _voice(cid: str, embedding: list[float], *, gender: str = "M", f0: float = 120.0) -> CharacterVoice:
    return CharacterVoice(
        character_id=cid,
        gender=gender,
        age="adult",
        f0_hz=f0,
        embedding=embedding,
        line_ids=[f"{cid}_l1"],
    )


def test_dataset_persists_registry_glossary_and_notes(tmp_path: Path):
    show = ShowDataset(tmp_path / "shows", "demo-show")
    show.ensure(source_lang="ko", target_lang="en")
    show.save_characters(
        [
            {
                "id": "CHAR_00",
                "display_name": "Lead",
                "embedding_centroid": [1.0, 0.0, 0.0],
                "gender": "M",
                "age": "adult",
                "f0_hz": 120.0,
                "anchor_voice": "male_guy",
                "locked": True,
                "sample_paths": ["samples/CHAR_00.wav"],
                "first_seen_episode": "ep01",
                "first_seen_line_ids": ["cue_0001"],
            }
        ]
    )
    upsert_glossary_terms(show, [{"source": "민수", "target": "Minsu", "tts_respelling": "Min soo", "kind": "name"}])
    show.add_human_note("Keep Minsu spelling", episode_id="ep01")
    show.append_jsonl("lines.jsonl", [{"episode_id": "ep01", "line_id": "cue_0001", "character_id": "CHAR_00", "anchor_voice": "male_guy"}])

    reloaded = ShowDataset(tmp_path / "shows", "demo-show")
    chars = reloaded.load_characters()
    assert chars[0]["id"] == "CHAR_00"
    assert chars[0]["locked"] is True
    assert reloaded.glossary_map()["민수"] == "Minsu"
    assert reloaded.read_jsonl("notes.jsonl")[0]["text"] == "Keep Minsu spelling"
    assert (reloaded.root / "manifest.json").exists()
    manifest = json.loads((reloaded.root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1


def test_registry_match_reuses_voice_and_registers_new_character(tmp_path: Path):
    show = ShowDataset(tmp_path / "shows", "demo-show")
    show.ensure()
    show.save_characters(
        [
            {
                "id": "CHAR_00",
                "embedding_centroid": [1.0, 0.0, 0.0],
                "gender": "M",
                "age": "adult",
                "f0_hz": 118.0,
                "anchor_voice": "male_guy",
                "anchor_path": "anchors/male.wav",
                "locked": True,
            }
        ]
    )
    same = _voice("CHAR_00", [0.99, 0.01, 0.0], f0=120.0)
    newbie = _voice("CHAR_01", [0.0, 1.0, 0.0], gender="F", f0=210.0)
    matched = match_characters_to_registry([same, newbie], show.load_characters(), show, episode_id="ep02")
    assert matched[0].character_id == "CHAR_00"
    assert matched[0].anchor_voice == "male_guy"
    assert matched[0].locked is True
    registry = register_new_characters(matched, show.load_characters(), show, episode_id="ep02")
    show.save_characters(registry)
    ids = {row["id"] for row in show.load_characters()}
    assert "CHAR_00" in ids
    assert any(row["id"] != "CHAR_00" and row["gender"] == "F" for row in show.load_characters())
    events = show.read_jsonl("events.jsonl")
    assert any(ev.get("kind") == "match" and ev.get("similarity", 0) >= MATCH_THRESHOLD for ev in events)
    assert any(ev.get("kind") == "register" for ev in events)


def test_ambiguous_match_is_not_auto_accepted(tmp_path: Path):
    show = ShowDataset(tmp_path / "shows", "demo-show")
    show.ensure()
    show.save_characters(
        [{"id": "CHAR_00", "embedding_centroid": [1.0, 0.0], "gender": "M", "f0_hz": 120.0, "anchor_voice": "a", "locked": True}]
    )
    # Cosine ~0.75 sits between ambiguous and match thresholds.
    probe = _voice("CHAR_09", [0.75, 0.66], f0=122.0)
    matched = match_characters_to_registry([probe], show.load_characters(), show, episode_id="ep03")
    assert matched[0].character_id == "CHAR_09"
    assert any(ev.get("kind") == "ambiguous_match_rejected" for ev in show.read_jsonl("events.jsonl"))


def test_glossary_consistency_and_compare_crosscheck(tmp_path: Path):
    show = ShowDataset(tmp_path / "shows", "demo-show")
    show.ensure()
    upsert_glossary_terms(show, [{"source": "민수", "target": "Minsu", "tts_respelling": "Minsu", "kind": "name"}])
    assert apply_glossary("민수 is here", show.load_glossary()) == "Minsu is here"
    flags = glossary_consistency_flags("민수 is here", "Minsoo is here", "Minsoo is here", show.load_glossary())
    assert "glossary_mismatch" in flags
    show.save_characters(
        [{"id": "CHAR_00", "anchor_voice": "male_guy", "f0_hz": 120.0, "locked": True, "gender": "M"}]
    )
    drift = crosscheck_against_archive(
        character_id="CHAR_00",
        anchor_voice="female_aria",
        dub_f0=210.0,
        registry=show.load_characters(),
        prior_lines=[{"character_id": "CHAR_00", "anchor_voice": "male_guy"}],
    )
    assert "voice_drift" in drift
    assert "f0_drift" in drift

    sr = 8000
    n = sr
    orig = np.zeros(n, dtype=np.float32)
    orig[1000:3000] = 0.2 * np.sin(2 * np.pi * 120 * np.arange(2000) / sr)
    bg = np.zeros(n, dtype=np.float32)
    fg = orig.copy()
    import soundfile as sf

    for name, audio in (("orig.wav", orig), ("bg.wav", bg), ("fg.wav", fg), ("mix.wav", bg + fg)):
        sf.write(str(tmp_path / name), audio, sr)
    report = {
        "segments": [
            {
                "dialogue_id": "cue_0001",
                "cue_start": 0.1,
                "cue_end": 0.4,
                "placed_start": 0.1,
                "placed_end": 0.4,
                "original_text": "민수 is here",
                "rewritten_text": "Minsoo is here",
                "asr_text": "Minsoo is here",
                "character_id": "CHAR_00",
                "anchor_voice": "female_aria",
                "stretch_factor": 1.0,
                "pitch_shift_semitones": 0.0,
            }
        ]
    }
    score = compare_episode(
        orig_wav=tmp_path / "orig.wav",
        no_vocals_wav=tmp_path / "bg.wav",
        dub_mix_wav=tmp_path / "mix.wav",
        dub_fg_wav=tmp_path / "fg.wav",
        sync_report=report,
        source_lang="ko",
        target_lang="en",
        out_dir=tmp_path / "cmp",
        show_dataset=show,
    )
    fails = score["rows"][0]["fails"]
    assert "glossary_mismatch" in fails
    assert "voice_drift" in fails
