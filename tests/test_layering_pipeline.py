from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from autodub.config import get_settings
from autodub.layering.compare import compare_episode
from autodub.layering.dsp import rms_db
from autodub.layering.gates import gate_acoustics, gate_back_asr, gate_source_understanding, gate_translation
from autodub.layering.invariants import PITCH_SHIFT_SEMITONES, STRETCH_FACTOR, assert_no_pitch_shift, assert_no_stretch
from autodub.layering.lines import SpokenLine, speech_presence
from autodub.layering.meaning import check_hard_invariants, extract_proper_nouns, strict_meaning_gate
from autodub.layering.mix import mix_background_and_foreground, residual_leak
from autodub.layering.lines import is_tonal_sfx
from autodub.layering.dsp import vote_gender_from_features
from autodub.layering.rewrite import check_hard_facts, judge_rewrite, polarity_is_negative, review_passes
from autodub.layering.voice import CharacterVoice, cluster_characters, save_voice_bank, swap_character_voice, vote_gender_age
from autodub.languages import is_english, is_supported_target_language, tts_route_for
from autodub.pipeline import DubPipeline


def test_defaults_forbid_stretch_and_pitch():
    settings = get_settings()
    assert settings.max_stretch_pct == 0.0
    assert settings.dialogue_pitch_semitones == 0.0
    assert settings.preserve_ambient_bed is False
    assert settings.pipeline_mode == "layering"
    assert_no_stretch(STRETCH_FACTOR)
    assert_no_pitch_shift(PITCH_SHIFT_SEMITONES)


def test_source_translation_and_back_asr_gates():
    src = gate_source_understanding("hello there", "hello there", source_lang="en")
    assert src.passed
    tr = gate_translation("hello there", "Hello there.", source_lang="en", target_lang="en")
    assert tr.passed
    bad = gate_translation("I will not go", "I will go", source_lang="en", target_lang="en")
    assert not bad.passed
    back = gate_back_asr("Hello there", "Hello there")
    assert back.passed
    miss = gate_back_asr("Hello there", "Goodbye now")
    assert not miss.passed


def test_acoustic_gate_flags_end_timing_and_gender():
    ok = gate_acoustics(
        orig_start=1.0,
        orig_end=2.0,
        placed_start=1.0,
        placed_end=2.05,
        orig_f0=120.0,
        dub_f0=125.0,
        orig_gender="M",
        dub_gender="M",
        orig_rms_db=-18.0,
        dub_rms_db=-17.0,
        orig_pauses=0,
        dub_pauses=0,
        orig_syllables=4,
        dub_syllables=4,
        orig_emotion="neutral",
        dub_emotion="neutral",
        orig_age="adult",
        dub_age="adult",
    )
    assert ok.passed
    late = gate_acoustics(
        orig_start=1.0,
        orig_end=2.0,
        placed_start=1.0,
        placed_end=2.40,
        orig_f0=120.0,
        dub_f0=210.0,
        orig_gender="M",
        dub_gender="F",
        orig_rms_db=-18.0,
        dub_rms_db=-17.0,
        orig_pauses=0,
        dub_pauses=0,
        orig_syllables=4,
        dub_syllables=4,
        orig_emotion="neutral",
        dub_emotion="neutral",
        orig_age="adult",
        dub_age="adult",
    )
    assert not late.passed
    assert "gender" in late.detail or "end" in late.detail


def test_rewrite_notes_store_required_fields_and_review():
    note = judge_rewrite(
        "Hello?",
        "What's going on?",
        needed_ms=-180,
        target_duration_s=0.7,
        achieved_duration_s=0.9,
    )
    payload = note.to_dict()
    for key in ("original", "final", "reason", "target_duration_s", "achieved_duration_s", "justification", "verdict"):
        assert key in payload
    assert "180" in note.reason
    assert review_passes(note)
    rejected = judge_rewrite("Wait 30 minutes", "Wait a bit", needed_ms=-200, target_duration_s=1.0, achieved_duration_s=1.4)
    assert rejected.verdict == "rejected"
    assert not review_passes(rejected)


def test_polarity_is_judged_by_meaning_not_the_word_not():
    assert polarity_is_negative("I refuse to go")
    assert not polarity_is_negative("I agree to go")
    facts = check_hard_facts("I refuse to go", "I agree to go")
    assert facts.polarity_flipped
    keep = check_hard_facts("Pay 30 dollars", "Pay 30 dollars now")
    assert keep.ok


def test_silent_cue_is_skipped_but_quiet_speech_is_kept():
    sr = 16000
    silent = np.zeros(sr, dtype=np.float32)
    quiet = (0.02 * np.sin(2 * np.pi * 180 * np.arange(sr) / sr)).astype(np.float32)
    loud = (0.2 * np.sin(2 * np.pi * 180 * np.arange(sr) / sr)).astype(np.float32)
    assert not speech_presence(silent, sr, 0.0, 1.0).present
    assert speech_presence(quiet, sr, 0.0, 1.0).present
    assert speech_presence(loud, sr, 0.0, 1.0).present
    assert "no speech" in speech_presence(silent, sr, 0.0, 1.0).reason


def test_voice_lock_clusters_and_persists(tmp_path: Path):
    sr = 16000
    vocals = tmp_path / "vocals.wav"
    t = np.arange(int(3.0 * sr)) / sr
    audio = np.zeros_like(t, dtype=np.float32)
    audio[:sr] = 0.2 * np.sin(2 * np.pi * 120 * t[:sr])
    audio[sr : 2 * sr] = 0.2 * np.sin(2 * np.pi * 210 * t[:sr])
    audio[2 * sr :] = 0.2 * np.sin(2 * np.pi * 122 * t[:sr])
    sf.write(str(vocals), audio, sr)
    lines = [
        SpokenLine(id="a", start=0.0, end=1.0, source_text="one", kind="asr", speaker="SPEAKER_00"),
        SpokenLine(id="b", start=1.0, end=2.0, source_text="two", kind="asr", speaker="SPEAKER_01"),
        SpokenLine(id="c", start=2.0, end=3.0, source_text="three", kind="asr", speaker="SPEAKER_00"),
    ]
    clustered, characters = cluster_characters(lines, vocals)
    assert len(characters) >= 2
    assert clustered[0].speaker == clustered[2].speaker
    bank = tmp_path / "voice_bank.json"
    characters[0].locked = True
    characters[0].anchor_voice = "locked-voice"
    save_voice_bank(bank, characters, show="demo")
    swapped = swap_character_voice(bank, characters[1].character_id, "alt-voice", lock=True)
    assert any(row.get("anchor_voice") == "alt-voice" and row.get("locked") for row in swapped["characters"])


def test_ambiguous_gender_does_not_flip():
    feat = {"f0_med": 165.0, "centroid_hz": 1500.0, "low_mid_ratio_db": 2.0}
    gender, _age, conf = vote_gender_age(feat, classifier_gender="F", same_speaker_gender="M", previous_gender="M")
    assert gender == "M" or conf < 0.7


def test_language_routing_uses_multilingual_for_non_english():
    assert is_english("en")
    assert is_supported_target_language("fr")
    assert tts_route_for("en", "chatterbox-turbo") == "chatterbox-turbo"
    assert tts_route_for("fr", "chatterbox-turbo") == "chatterbox"
    assert tts_route_for("ja", "chatterbox") == "chatterbox"


def test_mix_is_background_plus_foreground_without_source_leak():
    sr = 8000
    bg = np.zeros((sr, 2), dtype=np.float32)
    fg = np.zeros((sr, 2), dtype=np.float32)
    fg[100:200] = 0.1
    mixed = mix_background_and_foreground(bg, fg)
    leak = residual_leak(mixed, fg, bg)
    assert not leak["leak_detected"]
    leaked = mixed.copy()
    leaked[100:200] += 0.2
    dirty = residual_leak(leaked, fg, bg)
    assert dirty["leak_detected"]


def test_stub_layering_pipeline_end_to_end(tmp_data: Path, synth_video: Path):
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", show_id="layer-test", show_dir=tmp_data / "shows")
    out = tmp_data / "layer_out"
    outputs = DubPipeline(settings).run(synth_video, out, resume=False)
    report = json.loads(Path(outputs["sync_report"]).read_text(encoding="utf-8"))
    assert report["pipeline"] == "layering"
    assert report["no_time_stretch_verified"] is True
    assert report["no_pitch_shift_verified"] is True
    assert report["mix"] == "no_vocals + dubbed_fg"
    assert report["segments"]
    for seg in report["segments"]:
        assert seg["stretch_factor"] == 1.0
        assert seg["pitch_shift_semitones"] == 0.0
        assert "rewrite_notes" in seg
    assert Path(outputs["video"]).exists()
    assert Path(outputs["voice_bank"]).exists()
    assert Path(outputs["show_dataset"]).exists()
    assert (Path(outputs["show_dataset"]) / "characters.json").exists()
    assert Path(outputs["metadata_comparison"]).exists()
    mix, sr = sf.read(outputs["mixed_wav"])
    fg, _ = sf.read(outputs["dubbed_fg_vocals"])
    assert mix.shape[0] > 0 and fg.shape[0] > 0
    assert rms_db(np.asarray(fg)) > -60.0


def test_meaning_gate_rejects_fact_drift_and_accepts_faithful_rewrite():
    ok = strict_meaning_gate("Please wait here.", "Please wait here, as I said.")
    assert ok.passed
    bad = strict_meaning_gate("Wait 30 minutes", "Wait a bit")
    assert not bad.passed
    names = extract_proper_nouns("Park Wang-yeol called from Korea.")
    assert any("Park" in n or "Korea" in n or "Wang" in n for n in names)
    assert check_hard_invariants("Pay 30 dollars", "Pay 30 dollars now")[0]


def test_ambiguous_gender_band_does_not_flip_on_f0_alone():
    # 168 Hz with a low centroid stays male; two female votes are required to flip.
    assert vote_gender_from_features(168.0, 168.0, 1400.0, 8.0) == "M"
    assert vote_gender_from_features(190.0, 190.0, 1800.0, 4.0) == "F"


def test_ringtone_is_rejected_as_uncovered_speech():
    sr = 16000
    t = np.arange(sr) / sr
    tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    assert is_tonal_sfx(tone, sr)


def test_compare_command_writes_scorecard(tmp_path: Path):
    sr = 8000
    n = sr
    orig = np.zeros(n, dtype=np.float32)
    orig[1000:3000] = 0.2 * np.sin(2 * np.pi * 140 * np.arange(2000) / sr)
    bg = np.zeros(n, dtype=np.float32)
    fg = np.zeros(n, dtype=np.float32)
    fg[1000:3000] = 0.18 * np.sin(2 * np.pi * 140 * np.arange(2000) / sr)
    mix = bg + fg
    for name, audio in (("orig.wav", orig), ("bg.wav", bg), ("fg.wav", fg), ("mix.wav", mix)):
        sf.write(str(tmp_path / name), audio, sr)
    report = {
        "segments": [
            {
                "dialogue_id": "cue_0001",
                "cue_start": 0.1,
                "cue_end": 0.4,
                "placed_start": 0.1,
                "placed_end": 0.4,
                "original_text": "hello",
                "rewritten_text": "hello",
                "stretch_factor": 1.0,
                "pitch_shift_semitones": 0.0,
            }
        ]
    }
    report_path = tmp_path / "sync.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    score = compare_episode(
        orig_wav=tmp_path / "orig.wav",
        no_vocals_wav=tmp_path / "bg.wav",
        dub_mix_wav=tmp_path / "mix.wav",
        dub_fg_wav=tmp_path / "fg.wav",
        sync_report=report_path,
        source_lang="ko",
        target_lang="en",
        out_dir=tmp_path / "cmp",
    )
    assert score["total_lines"] == 1
    assert Path(score["txt"]).exists()
    assert score["no_time_stretch"] is True
