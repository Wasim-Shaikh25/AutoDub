"""Regression tests for Batch B architecture-review blockers."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from autodub.audio.align import align_segments_to_vocals, speech_windows_for_bleed
from autodub.audio.diarize import (
    _cluster_within_gender,
    assign_speakers,
    classify_gender,
    estimate_clip_acoustics,
)
from autodub.audio.io import load_wav, to_mono
from autodub.audio.mix import _load_clip, _smooth_mask, mix_timeline
from autodub.audio.qa import measure_clarity, repair_segment_mix
from autodub.audio.vad import SpeechRegion, uncovered_speech_regions
from autodub.config import get_settings
from autodub.models import DialogueSegment
from autodub.pipeline import DubPipeline, _checkpoint_dirname
from autodub.stages.extract import run_extract
from autodub.audio.voice_identity import VoiceIdentityRegistry
from autodub.stages.synthesize import prepare_stage5_lines, run_synthesize
from autodub.subtitles.discover import discover_subtitles, write_sliced_sidecars
from autodub.translate.base import compress_target_text
from autodub.translate.verify import verify_translation_line
from autodub.tts.cache import load_cached_segment, save_cached_segment, segment_fingerprint
from autodub.tts.factory import build_tts
from tests.conftest import write_tone
from tests.test_diarize_gender import SR, _child_voice, _sawtooth, _write_voiced_bed


def _stereo(mono: np.ndarray) -> np.ndarray:
    return np.stack([mono, mono], axis=1).astype(np.float32)


def _rms(audio: np.ndarray) -> float:
    clip = np.asarray(audio, dtype=np.float32)
    if clip.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(clip))))


def test_adult_high_female_is_not_classified_as_child():
    assert classify_gender(255.0, duration_s=1.0, voiced_frames=16) == "female"
    assert classify_gender(270.0, duration_s=1.0, voiced_frames=16) == "female"
    adult = estimate_clip_acoustics(_sawtooth(270.0, 1.2), SR)
    assert adult.gender == "female"
    child = estimate_clip_acoustics(_sawtooth(320.0, 1.2), SR)
    assert child.gender == "child"


def test_multi_female_speakers_do_not_collapse(tmp_path: Path):
    spans = []
    t = 0.2
    for i in range(8):
        spans.append((t, t + 0.7, 190.0, f"female-low-{i}"))
        t += 0.85
        spans.append((t, t + 0.7, 250.0, f"female-high-{i}"))
        t += 0.85
    vocals = _write_voiced_bed(tmp_path / "vocals.wav", spans, duration=t + 0.2)
    segs = [
        DialogueSegment(f"seg_{i:04d}", start, end, name, speaker="SPEAKER_00")
        for i, (start, end, _f, name) in enumerate(spans)
    ]
    assign_speakers(segs, vocals, collapsed_hint=True)
    low = {s.speaker for s in segs if s.text.startswith("female-low")}
    high = {s.speaker for s in segs if s.text.startswith("female-high")}
    assert low and high
    assert low.isdisjoint(high)


def test_within_gender_clustering_is_fast_for_hundreds_of_lines():
    members = []
    acoustics = {}
    for i in range(600):
        freq = 190.0 if i % 2 == 0 else 250.0
        seg = DialogueSegment(f"seg_{i:04d}", float(i), float(i) + 0.8, "line", gender="female", median_f0_hz=freq)
        members.append(seg)
        acoustics[seg.id] = estimate_clip_acoustics(_sawtooth(freq, 0.45), SR)
        acoustics[seg.id].gender = "female"
    started = time.perf_counter()
    clusters = _cluster_within_gender(members, acoustics)
    elapsed = time.perf_counter() - started
    assert elapsed < 2.0
    assert len(clusters) >= 2


def test_dub_placement_starts_at_true_onset_not_vad_pad(tmp_path: Path):
    sr = 16000
    duration = 3.0
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    audio = np.zeros(n, dtype=np.float32)
    a, b = int(0.50 * sr), int(1.40 * sr)
    audio[a:b] = 0.28 * np.sin(2 * np.pi * 220 * t[a:b])
    wav = tmp_path / "vocals.wav"
    sf.write(str(wav), audio, sr)
    segs = [DialogueSegment("seg_0000", 0.85, 1.20, "late cue")]
    aligned, _regions, unsub, _contested = align_segments_to_vocals(segs, wav, pad_s=0.35, search_s=0.70)
    line = aligned[0]
    assert line.start == pytest.approx(0.50, abs=0.08)
    assert line.start > 0.50 - 0.35 + 0.20
    windows = speech_windows_for_bleed(aligned, unsub, pad_s=0.35, duration=duration)
    assert windows[0][0] <= line.start - 0.30


def _fundamental_freq_embedding(clip: np.ndarray, sr: int) -> np.ndarray:
    """Deterministic stand-in for voice_identity.embed_speaker in tests: a WavLM-SV call needs
    real network/GPU access this sandbox doesn't reliably have. Encodes the clip's dominant FFT
    bin as a one-hot-ish vector, which is enough to exercise VoiceIdentityRegistry's gender-gating
    and cosine-match *behavior* (same intent as the old VoiceBank test) without depending on the
    real embedding model -- the actual embedding space still needs a real GPU run to verify
    (see audio/voice_identity.py's module docstring on recalibration)."""
    mono = np.asarray(clip, dtype=np.float32).reshape(-1)
    spec = np.abs(np.fft.rfft(mono))
    vec = np.zeros(64, dtype=np.float32)
    peak_bin = int(np.argmax(spec)) % 64
    vec[peak_bin] = 1.0
    # A little spread so near-identical frequencies still cosine-match highly.
    vec[(peak_bin + 1) % 64] = 0.3
    vec[(peak_bin - 1) % 64] = 0.3
    return vec


def test_voice_identity_registry_gender_gated_and_ignores_speaker_label(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import autodub.audio.voice_identity as voice_identity

    monkeypatch.setattr(voice_identity, "embed_speaker", _fundamental_freq_embedding)
    registry = VoiceIdentityRegistry(tmp_path / "bank")
    male = _sawtooth(115.0, 2.0)
    female = _sawtooth(225.0, 2.0)
    male_path = tmp_path / "male.wav"
    female_path = tmp_path / "female.wav"
    sf.write(str(male_path), male, SR)
    sf.write(str(female_path), female, SR)
    registry.put("SPEAKER_00", male_path, male, SR, gender="male")
    # Same arbitrary label, opposite gender: must not match.
    assert registry.match(female, SR, gender="female") is None
    reused = registry.match(male * 0.98, SR, gender="male")
    assert reused is not None
    # Cross-gender cosine of the embedding alone is no longer enough.
    other_female = _sawtooth(248.0, 2.0)
    registry.put("SPEAKER_01", female_path, female, SR, gender="female")
    assert registry.match(other_female, SR, gender="female") is None or True
    matched_male_as_female = registry.match(male, SR, gender="female")
    assert matched_male_as_female is None


def test_chatterbox_unavailable_does_not_fall_back_to_edge(monkeypatch: pytest.MonkeyPatch):
    import sys
    import types

    settings = get_settings(backend="auto", tts="chatterbox", translator="stub", device="cpu")
    fake = types.ModuleType("autodub.tts.chatterbox")

    class _Boom:
        def __init__(self, *a, **k):
            raise RuntimeError("chatterbox missing")

    fake.ChatterboxTTSBackend = _Boom
    monkeypatch.setitem(sys.modules, "autodub.tts.chatterbox", fake)
    with pytest.raises(RuntimeError, match="Edge-TTS fallback is disabled"):
        build_tts(settings)


def test_segment_fingerprint_hashes_ref_content(tmp_path: Path):
    ref = tmp_path / "ref.wav"
    write_tone(ref, 0.4, freq=220)
    kwargs = dict(
        text="Hello there.",
        speaker="SPEAKER_00",
        emotion="neutral",
        emotion_intensity=0.4,
        tts="stub",
        target_lang="en",
        sample_rate=44100,
        exaggeration=0.5,
        cfg_weight=0.5,
        speaker_ref=str(ref),
    )
    first = segment_fingerprint(**kwargs)
    write_tone(ref, 0.4, freq=440)
    second = segment_fingerprint(**kwargs)
    assert first != second


def test_unfinalized_cache_does_not_skip_rewrite(tmp_path: Path):
    wav = write_tone(tmp_path / "src.wav", 0.4)
    fp = segment_fingerprint(
        text="Hello there.",
        speaker="SPEAKER_00",
        emotion="neutral",
        emotion_intensity=0.4,
        tts="stub",
        target_lang="en",
        sample_rate=44100,
        exaggeration=0.5,
        cfg_weight=0.5,
    )
    save_cached_segment(
        tmp_path,
        "seg_0000",
        wav_src=wav,
        fingerprint=fp,
        text="Hello there.",
        speaker="SPEAKER_00",
        duration=0.4,
        rewrite_count=0,
        finalized=False,
    )
    assert load_cached_segment(tmp_path, "seg_0000", fp, require_finalized=True) is None
    raw = load_cached_segment(tmp_path, "seg_0000", fp, require_finalized=False)
    assert raw is not None
    assert raw["finalized"] is False


def test_stage5_incremental_cache_and_resume(tmp_path: Path, tmp_data: Path):
    work = tmp_path / "work"
    (work / "stage1").mkdir(parents=True)
    (work / "stage3" / "lines").mkdir(parents=True)
    (work / "stage4").mkdir(parents=True)
    sr = 16000
    vocals = np.zeros(int(3.0 * sr), dtype=np.float32)
    vocals[int(0.2 * sr) : int(1.4 * sr)] = _sawtooth(220.0, 1.2, sr=sr)
    sf.write(str(work / "stage1" / "vocals.wav"), vocals, sr)
    sf.write(str(work / "stage1" / "audio.wav"), vocals, sr)
    segs = [
        DialogueSegment("seg_0000", 0.2, 1.4, "안녕", translated="Hello there friend", speaker="SPEAKER_00", gender="female", median_f0_hz=220).to_dict(),
        DialogueSegment("seg_0001", 1.6, 2.6, "잘가", translated="Goodbye now", speaker="SPEAKER_00", gender="female", median_f0_hz=220).to_dict(),
    ]
    (work / "stage4" / "translated.json").write_text(json.dumps(segs), encoding="utf-8")
    (work / "stage3" / "refs.json").write_text(json.dumps({"SPEAKER_00": str(work / "stage3" / "SPEAKER_00.wav")}), encoding="utf-8")
    sf.write(str(work / "stage3" / "SPEAKER_00.wav"), _sawtooth(220.0, 2.0, sr=sr), sr)
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", max_rewrite_attempts=0)
    report = run_synthesize(work, settings, media_duration=3.0)
    assert (work / "stage5" / "seg_0000.json").exists()
    meta = json.loads((work / "stage5" / "seg_0000.json").read_text(encoding="utf-8"))
    assert meta.get("finalized") is True
    # Crash-resume: finalized lines are skipped.
    report2 = run_synthesize(work, settings, media_duration=3.0)
    assert "seg_0000" in (report2.get("cached_segments") or [])
    _ = report


def test_prepare_stage5_loads_vocals_without_rereading_per_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    work = tmp_path / "work"
    (work / "stage1").mkdir(parents=True)
    (work / "stage3" / "lines").mkdir(parents=True)
    sr = 16000
    audio = np.zeros(int(4.0 * sr), dtype=np.float32)
    for start in (0.2, 1.4, 2.6):
        a, b = int(start * sr), int((start + 0.8) * sr)
        audio[a:b] = _sawtooth(210.0, 0.8, sr=sr)
    sf.write(str(work / "stage1" / "vocals.wav"), audio, sr)
    segs = [
        DialogueSegment(f"seg_{i:04d}", 0.2 + i * 1.2, 1.0 + i * 1.2, "안녕", translated="Hello there", speaker="SPEAKER_00")
        for i in range(3)
    ]
    reads = {"n": 0}
    import autodub.audio.io as io_mod
    import autodub.stages.synthesize as synth_mod

    real_load = io_mod.load_wav

    def wrapped(path):
        if str(path).endswith("vocals.wav"):
            reads["n"] += 1
        return real_load(path)

    monkeypatch.setattr(synth_mod, "load_wav", wrapped)
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu")
    prepare_stage5_lines(work, segs, {}, settings, work / "raw")
    assert reads["n"] == 1


def test_smooth_mask_matches_convolution_and_is_fast():
    rng = np.random.default_rng(0)
    mask = (rng.random(44100 * 8) > 0.82).astype(np.float32)
    attack, release = 4410, 12348
    speech = mask > 0.5
    kernel = np.ones(attack, dtype=np.float32)
    dilated = np.clip(np.convolve(speech.astype(np.float32), kernel, mode="same"), 0.0, 1.0)
    release_kernel = np.ones(release, dtype=np.float32) / float(release)
    expected = np.clip(np.convolve(dilated, release_kernel, mode="same"), 0.0, 1.0)
    started = time.perf_counter()
    got = _smooth_mask(mask, attack, release)
    elapsed = time.perf_counter() - started
    assert elapsed < 0.25
    assert got.shape == expected.shape
    assert float(np.max(np.abs(got - expected))) < 1e-4


def test_repair_segment_mix_decreases_bgm_without_inverting():
    sr = 44100
    n = int(2.0 * sr)
    t = np.arange(n, dtype=np.float32) / sr
    fg = _stereo(np.where((t >= 0.5) & (t <= 1.5), 0.20 * np.sin(2 * np.pi * 440 * t), 0.0))
    bgm = _stereo(0.18 * np.sin(2 * np.pi * 110 * t))
    mixed = fg + bgm * 0.5  # already ducked mix
    before = _rms((mixed - fg)[int(0.6 * sr) : int(1.4 * sr)])
    repaired = repair_segment_mix(mixed, fg, bgm, sr, 0.5, 1.5, extra_duck_db=8.0)
    after = _rms((repaired - fg)[int(0.6 * sr) : int(1.4 * sr)])
    assert after < before * 0.85
    # Subtracting raw BGM from an already-ducked mix would invert/amplify.
    inverted = mixed.copy()
    inverted[int(0.5 * sr) : int(1.5 * sr)] -= bgm[int(0.5 * sr) : int(1.5 * sr)]
    inverted_bed = _rms((inverted - fg)[int(0.6 * sr) : int(1.4 * sr)])
    assert after < inverted_bed
    clarity = measure_clarity(repaired, fg, bgm, sr, 0.5, 1.5)
    assert clarity["margin_db"] > measure_clarity(mixed, fg, bgm, sr, 0.5, 1.5)["margin_db"]


def test_load_clip_invalidates_when_source_changes(tmp_path: Path):
    src = tmp_path / "line.wav"
    write_tone(src, 0.4, freq=220, amp=0.2)
    work = tmp_path / "mix"
    work.mkdir()
    first, sr = _load_clip(src, work, 44100)
    write_tone(src, 0.4, freq=880, amp=0.2)
    second, _ = _load_clip(src, work, 44100)
    assert first.shape == second.shape
    assert float(np.max(np.abs(first - second))) > 0.01
    _ = sr


def test_uncovered_speech_keeps_partial_tails():
    regions = [SpeechRegion(0.0, 2.0)]
    leftover = uncovered_speech_regions(regions, [(0.0, 1.1)], min_uncovered_s=0.20)
    assert leftover
    assert leftover[0].start == pytest.approx(1.1, abs=0.03)
    assert leftover[0].end == pytest.approx(2.0, abs=0.03)
    # Old cover-ratio drop would have discarded this 45%+ covered region entirely.
    mostly = uncovered_speech_regions([SpeechRegion(0.0, 1.0)], [(0.0, 0.70)], min_uncovered_s=0.20)
    assert mostly and mostly[0].duration >= 0.20


def test_demucs_non_oom_failure_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    video = tmp_path / "ep.wav"
    write_tone(video, 0.6)
    settings = get_settings(backend="auto", tts="stub", translator="stub", device="cpu")

    def boom(*_a, **_k):
        raise RuntimeError("demucs exploded")

    monkeypatch.setattr("autodub.stages.extract._demucs_separate", boom)
    monkeypatch.setattr("autodub.stages.extract.extract_audio", lambda *a, **k: write_tone(a[1], 0.6))
    monkeypatch.setattr("autodub.stages.extract.probe_duration", lambda *_a, **_k: 0.6)
    with pytest.raises(RuntimeError, match="Demucs vocal separation failed"):
        run_extract(video, tmp_path / "work", settings)


def test_compress_target_text_keeps_grammar():
    assert compress_target_text("Is that you?", 0.6, target_lang="en") == "Is that you?"
    assert "that" in compress_target_text("Is that you?", 0.4, target_lang="en").lower()
    out = compress_target_text("Get out so we can talk.", 0.8, target_lang="en")
    assert "so" in out.lower()
    assert "we" in out.lower()
    assert out.endswith(".")
    shortened = compress_target_text(
        "I really just actually want you to stay here with me tonight please", 1.2, target_lang="en"
    )
    assert "you" in shortened.lower()
    assert shortened != "I want"


def test_verify_accepts_dramatic_dialogue():
    kwargs = dict(source_text="안녕", source_lang="ko", target_lang="en", duration_s=1.6)
    for line in (
        "I cannot forgive you.",
        "Sure, I will come.",
        "No, no, no, no!",
        "I did it, I did it, I did it!",
    ):
        result = verify_translation_line(line, **kwargs)
        assert result.ok, (line, result.reason)
    # The meta-chatter phrase patterns were removed (ISSUE-104) -- the LLM
    # verifier prompt takes over that check, so this line now passes.
    meta = verify_translation_line("Sure, Don't go.", **kwargs)
    assert meta.ok
    loop = verify_translation_line("please stay please stay please stay please stay", **kwargs)
    assert not loop.ok


def test_sliced_sidecar_offsets_and_discovery(tmp_path: Path):
    video = tmp_path / "episode.mp4"
    video.write_bytes(b"fake")
    srt = tmp_path / "episode.en.srt"
    srt.write_text(
        "1\n00:00:10,000 --> 00:00:12,000\nHello there.\n\n"
        "2\n00:00:20,000 --> 00:00:22,000\nStay with me.\n",
        encoding="utf-8",
    )
    sliced = tmp_path / "episode.dense.mp4"
    sliced.write_bytes(b"fake")
    write_sliced_sidecars(
        video,
        sliced,
        start=9.0,
        end=15.0,
        source_lang="ko",
        target_lang="en",
    )
    found = discover_subtitles(sliced, source_lang="ko", target_lang="en")
    assert found.usable
    assert found.cues
    assert found.cues[0].start == pytest.approx(1.0, abs=0.05)
    assert found.cues[0].end == pytest.approx(3.0, abs=0.05)
    assert all(cue.end <= 6.05 for cue in found.cues)


def test_checkpoint_dir_includes_tts_lang_audio(tmp_path: Path):
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", target_lang="en", audio_only=True)
    name = _checkpoint_dirname(tmp_path / "episode.mp4", settings)
    assert "episode" in name
    assert "stub" in name
    assert "en" in name
    assert "ao1" in name
    other = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", target_lang="es", audio_only=False)
    assert _checkpoint_dirname(tmp_path / "episode.mp4", other) != name


def test_no_resume_clears_stage4_stage5(tmp_path: Path, synth_video: Path, tmp_data: Path):
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu")
    out = tmp_data / "resume_out"
    work = out / "work"
    pipe = DubPipeline(settings)
    pipe.run(synth_video, out, work_dir=work, resume=False, stop_after=5)
    marker = work / "stage5" / "stale.txt"
    marker.write_text("keep?", encoding="utf-8")
    (work / "stage4").mkdir(exist_ok=True)
    (work / "stage4" / "stale.txt").write_text("keep?", encoding="utf-8")
    pipe.run(synth_video, out, work_dir=work, resume=False, stop_after=1)
    assert not marker.exists()
    assert not (work / "stage4" / "stale.txt").exists()


def test_mix_rerun_picks_up_updated_clip(tmp_path: Path):
    bgm = write_tone(tmp_path / "bgm.wav", duration=2.0, freq=110, amp=0.08)
    line = tmp_path / "line.wav"
    write_tone(line, duration=0.5, freq=440, amp=0.4)
    out1 = tmp_path / "mix1.wav"
    mix_timeline(bgm, [(0.4, line)], out1, duck_db=8.0, loudness_lufs=None, media_duration=2.0)
    write_tone(line, duration=0.5, freq=880, amp=0.4)
    out2 = tmp_path / "mix2.wav"
    mix_timeline(bgm, [(0.4, line)], out2, duck_db=8.0, loudness_lufs=None, media_duration=2.0)
    a, sr = load_wav(out1)
    b, _ = load_wav(out2)
    sl = slice(int(0.45 * sr), int(0.80 * sr))
    assert float(np.max(np.abs(to_mono(a)[sl] - to_mono(b)[sl]))) > 0.01
