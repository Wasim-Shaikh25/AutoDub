from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from autodub.asr.gap_recovery import recover_speech_gaps, speech_gaps
from autodub.chunks import keyframe_at_or_before, prepare_shared_voice_bank, run_chunk
from autodub.config import get_settings
from autodub.emotion import classify_line_emotion, infer_emotion_offline
from autodub.gpu import (
    effective_ram_limit_bytes,
    fake_gpu,
    plan_tts_workers,
    workers_for_ram,
)
from autodub.models import DialogueSegment
from autodub.sync.pauses import split_on_internal_pauses
from autodub.translate.verify import is_suspicious_translation, verify_translation_line
from autodub import pipeline as pipeline_mod
from tests.conftest import write_dialogue_bed
from autodub.audio.ffmpeg import run_ffmpeg


def test_ram_clamp_limits_a40_workers_on_50gb_container():
    plan = plan_tts_workers(
        [fake_gpu(48, name="NVIDIA A40")],
        backend="chatterbox-turbo",
        device="cuda",
        cpu_count=32,
        ram_limit_gb=50.0,
        ram_available_gb=50.0,
    )
    assert plan.vram_workers >= 11
    assert plan.ram_workers < plan.vram_workers
    assert plan.clamped == plan.ram_workers
    assert plan.clamped >= 1
    # 3 workers peaked at 50.5 GiB, which does not fit a 50 GB cap, so this plans 2.
    assert plan.clamped == 2
    ada = plan_tts_workers(
        [fake_gpu(20, name="NVIDIA RTX 4000 Ada")],
        backend="chatterbox-turbo",
        device="cuda",
        cpu_count=16,
        ram_limit_gb=57.7,
        ram_available_gb=57.7,
    )
    assert ada.clamped == 3


def test_workers_for_ram_never_returns_zero():
    assert workers_for_ram(8.0, available_gb=6.0) == 1
    assert workers_for_ram(50.0, per_worker_gb=5.5, reserve_gb=12.0) >= 1


def test_cgroup_sentinel_above_host_ram_is_ignored(tmp_path: Path):
    root = tmp_path / "cgroup"
    root.mkdir()
    (root / "memory.max").write_text(str(1 << 62), encoding="utf-8")
    host = 50 * 1024**3
    limit = effective_ram_limit_bytes(host_bytes=host, cgroup_root=root, proc_cgroup=tmp_path / "missing")
    assert limit == host


def test_effective_ram_takes_minimum_of_host_and_cgroup(tmp_path: Path):
    root = tmp_path / "cgroup"
    root.mkdir()
    (root / "memory.max").write_text(str(50 * 1024**3), encoding="utf-8")
    host = 128 * 1024**3
    limit = effective_ram_limit_bytes(host_bytes=host, cgroup_bytes=50 * 1024**3)
    assert limit == 50 * 1024**3
    _ = root


def test_pause_split_uses_short_word_gaps():
    seg = DialogueSegment(
        "seg_0000",
        0.0,
        4.0,
        "hello there friend",
        words=[
            {"word": "hello", "start": 0.0, "end": 0.4},
            {"word": "there", "start": 0.90, "end": 1.3},
            {"word": "friend", "start": 1.4, "end": 1.8},
        ],
    )
    parts = split_on_internal_pauses([seg], pause_s=0.45)
    assert len(parts) == 2
    assert parts[0].text.startswith("hello")
    assert "there" in parts[1].text


def test_speech_gaps_finds_long_uncovered_windows():
    segs = [
        DialogueSegment("seg_0000", 2.0, 4.0, "hello"),
        DialogueSegment("seg_0001", 30.0, 32.0, "later"),
    ]
    gaps = speech_gaps(segs, 40.0, min_gap_s=1.5)
    assert (4.0, 30.0) in gaps
    assert (32.0, 40.0) in gaps


def test_gap_recovery_adds_missing_speech(tmp_path: Path):
    sr = 16000
    duration = 8.0
    audio = np.zeros(int(duration * sr), dtype=np.float32)
    t = np.arange(audio.size, dtype=np.float32) / sr
    audio[int(0.2 * sr) : int(1.2 * sr)] = 0.3 * np.sin(2 * np.pi * 220 * t[int(0.2 * sr) : int(1.2 * sr)])
    audio[int(4.0 * sr) : int(6.0 * sr)] = 0.3 * np.sin(2 * np.pi * 240 * t[int(4.0 * sr) : int(6.0 * sr)])
    wav = tmp_path / "vocals.wav"
    sf.write(str(wav), audio, sr)
    existing = [DialogueSegment("seg_0000", 0.2, 1.2, "안녕하세요", speaker="SPEAKER_00")]

    def fake_slice(path, offset):
        return [DialogueSegment("gap", offset + 0.1, offset + 1.6, "다시 말해요", speaker="SPEAKER_00")]

    recovered = recover_speech_gaps(existing, wav, transcribe_slice=fake_slice)
    assert len(recovered) >= 2
    assert any("다시" in (seg.text or "") for seg in recovered)


def test_truncated_nllb_clause_is_suspicious():
    suspicious, reason = is_suspicious_translation(
        "Because the system created by the galvanic matrix was heavily corporatised and fixed, the system was",
        source_text="가광렬이 만들어 온 시스템",
        source_lang="ko",
        target_lang="en",
        duration_s=6.0,
    )
    assert suspicious
    assert reason == "truncated"
    checked = verify_translation_line(
        "South Korea is no longer a drug-free country.",
        source_text="한국도 더 이상 마약청정국이 아닙니다.",
        source_lang="ko",
        target_lang="en",
        duration_s=3.0,
    )
    assert checked.ok


def test_documentary_line_is_not_tagged_angry_or_excited():
    tag = classify_line_emotion(
        "I regret taking meth the most.",
        intensity_mean=0.14,
        intensity_peak=0.31,
        intensity_std=0.05,
        intensity_class="normal",
        f0_std=18.0,
        f0_slope=4.0,
        cadence=3.2,
        tone="mid",
        speaker_median_rms=0.12,
        tagged=infer_emotion_offline("I regret taking meth the most."),
    )
    assert tag.emotion not in {"angry", "excited"}
    assert tag.intensity <= 0.55


@pytest.fixture()
def gop_video(tmp_path: Path) -> Path:
    wav = write_dialogue_bed(tmp_path / "bed.wav")
    video = tmp_path / "ep.mp4"
    run_ffmpeg(
        [
            "-f", "lavfi", "-i", "color=c=black:s=320x240:d=6:r=24", "-i", str(wav),
            "-c:v", "libx264", "-g", "24", "-keyint_min", "24", "-sc_threshold", "0",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video),
        ]
    )
    return video


def test_reuse_prepare_skips_stages_1_to_3_even_with_slice_padding(tmp_path, gop_video, monkeypatch):
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", audio_only=True)
    prep = tmp_path / "out" / "_prepare"
    bank = tmp_path / "out" / "voice_bank"
    prepare_shared_voice_bank(gop_video, prep, settings, voice_bank_dir=bank)
    from autodub import chunks as chunks_mod

    real = chunks_mod.probe_duration

    def padded(path):
        value = real(path)
        if Path(path).name.startswith("chunk_"):
            return value + 0.50
        return value

    monkeypatch.setattr(chunks_mod, "probe_duration", padded)

    def boom(*a, **k):
        raise AssertionError("stage 1-3 must not run when the prepare pass is reused")

    for name in ("run_extract", "run_transcribe", "run_speaker_refs"):
        monkeypatch.setattr(pipeline_mod, name, boom)
    meta = run_chunk(
        gop_video,
        tmp_path / "out" / "c",
        settings,
        start=2.5,
        end=6.0,
        index=1,
        count=2,
        voice_bank_dir=bank,
        resume=False,
        reuse_prepared=prep,
    )
    assert Path(meta["outputs"]["mixed_wav"]).exists()
    ckpt = json.loads(next(Path(meta["output_dir"]).glob(".work_*/checkpoint.json")).read_text(encoding="utf-8"))
    assert {1, 2, 3} <= set(ckpt["completed_stages"])


def test_keyframe_lookahead_finds_first_frame_after_negative_start(gop_video):
    assert keyframe_at_or_before(gop_video, -0.02) == pytest.approx(0.0, abs=0.05)


def test_measure_script_help_lists_tts_workers():
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(root / "scripts" / "measure_chunking.py"), "--help"],
        capture_output=True,
        text=True,
        cwd=root,
    )
    assert proc.returncode == 0
    assert "--tts-workers" in proc.stdout


def _sawtooth(freq: float, duration: float, sr: int = 16000, amp: float = 0.4) -> np.ndarray:
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    wave = 2.0 * (t * freq - np.floor(0.5 + t * freq))
    return (amp * wave).astype(np.float32)


def test_gender_matching_ref_stays_on_the_same_speaker(tmp_path: Path):
    from autodub.audio.diarize import clear_wav_analysis_cache, gender_compute_count
    from autodub.stages.synthesize import (
        _Stage5PrepCache,
        _gender_matching_ref,
        _speaker_segment_ids,
    )

    work = tmp_path / "work"
    raw_dir = work / "stage5" / "raw"
    lines = work / "stage3" / "lines"
    raw_dir.mkdir(parents=True)
    lines.mkdir(parents=True)
    (work / "stage2").mkdir()
    sr = 16000
    sf.write(str(work / "stage3" / "SPEAKER_1.wav"), _sawtooth(220.0, 1.2), sr)
    sf.write(str(lines / "seg_a.wav"), _sawtooth(220.0, 1.0), sr)
    sf.write(str(lines / "seg_b.wav"), _sawtooth(115.0, 1.0), sr)
    sf.write(str(lines / "seg_other.wav"), _sawtooth(110.0, 1.0), sr)
    sf.write(str(lines / "SPEAKER_10_trap.wav"), _sawtooth(110.0, 1.0), sr)
    (work / "stage2" / "segments.json").write_text(
        json.dumps(
            [
                {"id": "seg_a", "speaker": "SPEAKER_1"},
                {"id": "seg_b", "speaker": "SPEAKER_1"},
                {"id": "seg_other", "speaker": "SPEAKER_10"},
                {"id": "SPEAKER_10_trap", "speaker": "SPEAKER_10"},
            ]
        ),
        encoding="utf-8",
    )
    item = {
        "seg": DialogueSegment("seg_a", 0.0, 1.0, "hello", speaker="SPEAKER_1", gender="male"),
        "raw_path": raw_dir / "seg_a.wav",
        "speaker_ref": work / "stage3" / "SPEAKER_1.wav",
    }
    (raw_dir / "seg_a.wav").write_bytes(b"")
    clear_wav_analysis_cache()
    cache = _Stage5PrepCache()
    speaker_ids = _speaker_segment_ids(work)
    chosen = _gender_matching_ref(item, "male", cache=cache, speaker_ids=speaker_ids)
    assert chosen is not None
    assert chosen.name == "seg_b.wav"
    assert "SPEAKER_10" not in chosen.name
    first = gender_compute_count()
    again = _gender_matching_ref(item, "male", cache=cache, speaker_ids=speaker_ids)
    assert again == chosen
    assert gender_compute_count() == first
    assert speaker_ids["SPEAKER_1"] == ["seg_a", "seg_b"]
    assert "SPEAKER_10_trap" not in speaker_ids["SPEAKER_1"]
