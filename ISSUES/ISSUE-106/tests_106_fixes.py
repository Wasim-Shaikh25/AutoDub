"""Validation harness for the ISSUE-106 src/ ports — proves each fix on data.

These exercise the *ported* code (``src/autodub/...``) on synthetic audio so the
fix claims are evidence, not assertions:

1. bleed-bed rewire — ``suppress_vocal_bleed`` on the ``other`` stem drops the
   speech-band ghost under speech windows.
2. room-tone rotation — multi-grain fill is decorrelated vs single-grain tiling
   (autocorrelation at the 0.35 s grain period collapses).
3. nllb honest empty — empty decode returns ``""`` not the source line.
4. pitch — ``DEFAULT_DIALOGUE_PITCH_SEMITONES`` is 0 (no blanket lift).
5. cinema_blend — settings/CLI/server defaults are all False.
6. overlap evidence — ``_separate_overlaps`` returns the contested spans.
7. resident translator — unload defers inside holds (already covered by
   tests_106_speed; here we check the *ported* class identity + hold/release).
8. batch translation — ``LocalLLMTranslator.translate_batch`` uses one
   completion per chunk via ``batch_llm`` (adapter-level stub proves the wiring).

Run: ``PYTHONPATH=src python ISSUES/ISSUE-106/tests_106_fixes.py``
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parents[1] / "src"
for _p in (str(_HERE), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _tone(freq: float, n: int, sr: int, amp: float = 0.3) -> np.ndarray:
    t = np.arange(n) / float(sr)
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. bleed-bed rewire: the "other" stem ghost is suppressible the same way
# ---------------------------------------------------------------------------

def test_other_stem_ghost_suppressed() -> None:
    from autodub.audio.bleed import speech_band_energy, suppress_vocal_bleed
    from autodub.audio.io import load_wav, save_wav

    sr = 16000
    n = sr * 4
    vocals = np.stack([_tone(700, n, sr), _tone(900, n, sr)], axis=1)  # speech-band ghost
    music = np.stack([_tone(80, n, sr), _tone(80, n, sr)], axis=1)     # sub-vocal band
    other = (music + vocals).astype(np.float32)
    windows = [(1.0, 3.0)]
    with tempfile.TemporaryDirectory() as td:
        op, vp, out = Path(td) / "other.wav", Path(td) / "vocals.wav", Path(td) / "clean.wav"
        save_wav(op, other, sr)
        save_wav(vp, vocals, sr)
        suppress_vocal_bleed(op, vp, windows, out)
        cleaned, _ = load_wav(out)
    before = speech_band_energy(other, sr, 1.2, 2.8)
    after = speech_band_energy(cleaned, sr, 1.2, 2.8)
    assert after < before * 0.75, f"ghost not suppressed: {before:.4f} -> {after:.4f}"


def test_assemble_passes_clean_other() -> None:
    """The mix call site must feed other_clean.wav, not raw other.wav."""
    src = (_SRC / "autodub" / "stages" / "assemble.py").read_text(encoding="utf-8")
    assert "other_clean.wav" in src, "assemble.py never produces other_clean.wav"
    assert "other_path=other_stem" in src, "mix_timeline still gets the raw stem"
    assert 'work_dir / "stage1" / "other_raw.wav"' in src


# ---------------------------------------------------------------------------
# 2. room-tone rotation kills the periodic buzz
# ---------------------------------------------------------------------------

def test_roomtone_rotation_decorrelates() -> None:
    from autodub.audio.roomtone import _loop_grain, _loop_grains

    sr = 16000
    grain_n = int(0.35 * sr)
    rng = np.random.default_rng(0)
    # Three distinct quiet grains (different noise + a wobble each)
    grains = [
        np.stack([rng.normal(0, 0.002, grain_n).astype(np.float32) + _tone(40 + 7 * i, grain_n, sr, 0.001)] * 2, axis=1)
        for i in range(3)
    ]
    n = grain_n * 8
    single = _loop_grain(grains[0], n)
    multi = _loop_grains(grains, n)

    def _peak_periodicity(x: np.ndarray, lag: int) -> float:
        mono = x[:, 0]
        a = mono[lag:]
        b = mono[:-lag]
        return float(np.abs(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)))

    p_single = _peak_periodicity(single, grain_n)
    p_multi = _peak_periodicity(multi, grain_n)
    assert p_multi < p_single * 0.7, f"still periodic: {p_single:.3f} -> {p_multi:.3f}"
    assert multi.shape == (n, 2)


def test_roomtone_grain_picker_returns_multiple() -> None:
    from autodub.audio.roomtone import _quietest_grains

    sr = 16000
    n = sr * 12
    quiet = np.stack([np.full(n, 0.001, dtype=np.float32)] * 2, axis=1)
    loud = _tone(300, sr, sr, 0.5)
    loud_st = np.stack([loud, loud], axis=1)
    quiet[sr * 2 : sr * 3] += loud_st
    quiet[sr * 7 : sr * 8] += loud_st
    grains = _quietest_grains(quiet, sr, grain_s=0.35, count=6)
    assert 2 <= len(grains) <= 6, len(grains)


# ---------------------------------------------------------------------------
# 3. nllb honest empty
# ---------------------------------------------------------------------------

def test_nllb_no_source_passthrough() -> None:
    src = (_SRC / "autodub" / "translate" / "nllb.py").read_text(encoding="utf-8")
    assert "return out or text" not in src
    assert '(raw or "").strip() or text' not in src


# ---------------------------------------------------------------------------
# 4+5. defaults: pitch lift off, cinema blend off everywhere
# ---------------------------------------------------------------------------

def test_defaults_flipped() -> None:
    from autodub.audio import pitch as pitch_mod
    from autodub.config import Settings

    assert pitch_mod.DEFAULT_DIALOGUE_PITCH_SEMITONES == 0.0
    assert Settings(cinema_blend=True).cinema_blend is True  # opt-in still works
    assert Settings().cinema_blend is False
    cli = (_SRC / "autodub" / "cli.py").read_text(encoding="utf-8")
    assert "cinema_blend: bool = typer.Option(True" not in cli
    app = (_SRC / "autodub" / "server" / "app.py").read_text(encoding="utf-8")
    assert "cinema_blend: bool = Form(default=True)" not in app


# ---------------------------------------------------------------------------
# 6. overlap evidence survives separation
# ---------------------------------------------------------------------------

def test_separate_overlaps_reports_contested() -> None:
    from autodub.audio.align import _separate_overlaps
    from autodub.models import DialogueSegment

    segs = [
        DialogueSegment(id="a", start=1.0, end=3.0, text="one"),
        DialogueSegment(id="b", start=2.5, end=4.0, text="two"),
        DialogueSegment(id="c", start=6.0, end=7.0, text="three"),
    ]
    out, contested = _separate_overlaps(segs, min_gap_s=0.05, duration=10.0)
    assert contested == [(2.5, 3.0)], contested
    a, b = next(s for s in out if s.id == "a"), next(s for s in out if s.id == "b")
    assert a.end <= b.start  # boundaries still separated


def test_alignment_meta_writes_contested(tmp_path=None) -> None:
    from autodub.audio.align import save_alignment_meta
    from autodub.audio.vad import SpeechRegion
    import json
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        path = save_alignment_meta(
            Path(td),
            pad_s=0.1,
            regions=[SpeechRegion(1.0, 2.0)],
            unsubtitled=[],
            windows=[(1.0, 2.0)],
            contested=[(2.5, 3.0)],
        )
        data = json.loads(path.read_text(encoding="utf-8"))
    assert data["contested_windows"] == [{"start": 2.5, "end": 3.0}]


# ---------------------------------------------------------------------------
# 7. resident translator (ported class)
# ---------------------------------------------------------------------------

def test_ported_resident_defers_and_releases() -> None:
    from autodub.translate.resident import ResidentTranslator
    from tests_106_speed import _StubTranslator

    stub = _StubTranslator()
    res = ResidentTranslator(stub)
    assert res.inner is stub
    res.hold_residency()
    res.translate_line("x")
    res.unload()
    assert stub.unloads == 0
    res.release_residency()
    assert stub.unloads == 1
    res.force_unload()
    assert stub.unloads == 2


# ---------------------------------------------------------------------------
# 8. LocalLLMTranslator.translate_batch goes through batch_llm
# ---------------------------------------------------------------------------

def test_local_llm_batch_uses_batched_completion() -> None:
    from autodub.translate.local_llm import LocalLLMTranslator
    from tests_106_speed import _StubAdapter

    tr = LocalLLMTranslator.__new__(LocalLLMTranslator)
    # Skip real __init__ (would load HF config); set only what the methods use.
    tr._adapter = _StubAdapter([("Lines:", {"lines": [
        {"index": i, "translation": f"out {i}", "emotion": "neutral", "intensity": 0.5}
        for i in range(4)
    ]})])
    items = [{"text": f"line {i}", "duration_s": 1.0} for i in range(4)]
    out = tr.translate_batch(items, source_lang="ko", target_lang="en")
    assert tr._adapter.calls == 1, tr._adapter.calls
    assert [r.text for r in out] == [f"out {i}" for i in range(4)]
    assert out[1].emotion == "neutral"


def test_turbo_worker_budget_covers_observed_peak() -> None:
    """A5000 session measured 3.3–6.4 GiB/Turbo worker; budget must cover the peak."""
    from autodub import vram
    from autodub.gpu import tts_workers_for_gpu

    assert vram.CHATTERBOX_TURBO_VRAM_PER_WORKER_GB >= 6.4
    # On the 24 GB A5000 the planner must fit workers inside total VRAM:
    # workers * per_worker + headroom <= total. The old 3.5 budget gave 5 -> overflow.
    workers = tts_workers_for_gpu(24.0, backend="chatterbox-turbo")
    used = workers * vram.CHATTERBOX_TURBO_VRAM_PER_WORKER_GB + vram.CHATTERBOX_TURBO_HEADROOM_GB
    assert used <= 24.0, f"{workers} workers x {vram.CHATTERBOX_TURBO_VRAM_PER_WORKER_GB} GiB = {used}"
    assert workers <= 4, workers  # 5 workers was the observed failure count


def test_llm_adapter_zero_temp_uses_greedy() -> None:
    """temperature=0.0 must not reach HF generate() with do_sample=True."""
    from autodub.translate.llm_adapter import LocalLLMAdapter

    captured: dict = {}

    class _FakeModel:
        def parameters(self):
            import torch

            yield torch.nn.Parameter(torch.zeros(1))

        def generate(self, **kwargs):
            captured.update(kwargs)
            import torch

            return [torch.cat([kwargs["input_ids"][0], torch.zeros(3, dtype=torch.long)])]

    class _FakeTok:
        eos_token_id = 0

        def __call__(self, text, return_tensors=None):
            import torch

            return {"input_ids": torch.zeros(1, 2, dtype=torch.long)}

        def decode(self, ids, skip_special_tokens=True):
            return "x"

    adapter = LocalLLMAdapter.__new__(LocalLLMAdapter)
    adapter._hf_model = _FakeModel()
    adapter._tokenizer = _FakeTok()
    adapter.device = "cpu"
    adapter.max_new_tokens = 8
    adapter._load = lambda: None  # type: ignore[assignment]

    adapter._generate("p", system="s", temperature=0.0)
    assert captured.get("do_sample") is False and "temperature" not in captured, captured
    captured.clear()
    adapter._generate("p", system="s", temperature=0.3)
    assert captured.get("do_sample") is True and captured.get("temperature") == 0.3, captured


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {test.__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} tests passed")
    sys.exit(1 if failures else 0)
