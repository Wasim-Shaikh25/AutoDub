"""
v3.6 item 49 -- TTS backend abstraction + IndexTTS-2.5 alternative engine.

Design source: `experiments/layer_pipeline/v3.x/v3.6/NOTES.md`, section 2
("v3.6 Expressive Backend Plan"), written by Grok Bot on 2026-12-30 from a
real 10-line GPU emotion comparison (`out/emotion_research/gpu_poc/emotion_poc/
j2_emotion_report.json`): IndexTTS-2.5 scored avg expression 54.19/100 vs
Chatterbox's 37.77/100, but ASR pass rate 6/10 vs Chatterbox's 9/10.

Scope and honesty (read before changing default behaviour):

- Default backend is, and must stay, "chatterbox" -- byte-for-byte the same
  code path `layer_dub_pipeline.py` already used before this module existed.
- "indextts25" is an ALTERNATIVE backend behind `--tts-backend indextts25`.
  The real `index-tts` package is not on PyPI (see `scripts/install_indextts2.sh`:
  it is a git clone of https://github.com/index-tts/index-tts plus a multi-GB
  weights download from `IndexTeam/IndexTTS-2` on the Hugging Face Hub). This
  machine is CPU-only, has no GPU, and was told not to request one for this
  task, so the real model was never imported, loaded, or run here. Nothing in
  this module can honestly claim to have heard IndexTTS-2.5 audio or to have
  reproduced the GPU report's 54.19/100 score.
- `IndexTTS25Backend.is_available()` reports whether the real package is
  importable. On this machine it reports False, and every code path that
  would call it instead raises `BackendUnavailableError`, which
  `select_best_of_n`'s caller (`layer_dub_pipeline.py`) catches and falls back to
  the Chatterbox backend with a logged reason -- exactly the "fallback to
  Chatterbox if the alternative backend fails/unavailable" behaviour the
  handoff asked for.
- `DryRunIndexTTS25Backend` exists only so the plumbing (CLI flag, best-of-N
  selection, dual-prompt call shape, energy-transfer hook) can be unit
  tested without the real model. It returns deterministic silence of the
  requested duration and is clearly logged as a stub. It must never be
  selected by `build_backend()` outside of tests.

What is real in this module:
- The `TTSBackend` protocol both engines implement (Chatterbox now goes
  through it too -- this is the "clean abstraction instead of if/else
  everywhere" the handoff asked for).
- `select_best_of_n`: the 4-gate ranking algorithm from NOTES.md section 2,
  item 3 ("Generate-N Rerank"), operating on plain metric dicts. This is
  pure logic with no model calls, so it is exactly what the unit tests
  verify.
- `energy_envelope_transfer`: a real, duration-preserving RMS envelope
  transfer (no time-stretch, no pitch-shift), matching NOTES.md section 2
  item 4. This one *can* run on CPU with only numpy, and is exercised by a
  real (non-mocked) unit test on synthetic sine waves.
"""

from __future__ import annotations

import abc
import dataclasses
import logging
from typing import Callable, Optional, Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger("autodub.v36.tts_backends")


class BackendUnavailableError(RuntimeError):
    """Raised when a TTS backend's real implementation cannot run here."""


# --------------------------------------------------------------------------
# Backend protocol
# --------------------------------------------------------------------------

@runtime_checkable
class TTSBackend(Protocol):
    """Common interface both Chatterbox and IndexTTS-2.5 implement.

    `synthesize` always returns (wav: np.ndarray float32 mono, sample_rate: int).
    `emo_ref_wav` is only used by backends that separate speaker identity from
    emotion (IndexTTS-2.5); Chatterbox ignores it because it conditions on a
    single `audio_prompt_path` for both.
    """

    name: str

    def is_available(self) -> bool:
        ...

    def synthesize(
        self,
        text: str,
        voice_ref_path: str,
        *,
        target_lang: str = "en",
        temperature: float = 0.45,
        exaggeration: float = 0.50,
        cfg_weight: float = 0.50,
        emo_ref_wav: Optional[np.ndarray] = None,
        emo_ref_sr: Optional[int] = None,
        emo_alpha: float = 0.65,
        seed: Optional[int] = None,
    ) -> tuple:
        ...


class ChatterboxBackend:
    """Wraps the existing `synth_tts_v35` / `v34.synth_tts` call so the
    default pipeline path goes through the same `TTSBackend` interface as
    any future engine, with NO behaviour change versus the pre-v3.6 code.
    """

    name = "chatterbox"

    def __init__(self, model, tts_kind: str, sample_rate: int, synth_fn: Callable, rng_run_fn: Optional[Callable] = None):
        """
        model: the loaded Chatterbox model object (from `v34.load_specific_tts`).
        tts_kind: "ChatterboxTTS" | "ChatterboxTurboTTS" | "ChatterboxMultilingualTTS".
        sample_rate: the model's native sample rate (`tts_sr` in layer_dub_pipeline.py).
        synth_fn: the existing `synth_tts_v35` function (kept as a dependency,
            not reimplemented, so this is a pure wrapper).
        rng_run_fn: optional `UnifiedRngGuard.run_seeded`-style callable for
            deterministic seeding; if omitted, synth_fn is called directly.
        """
        self.model = model
        self.tts_kind = tts_kind
        self.sample_rate = sample_rate
        self._synth_fn = synth_fn
        self._rng_run_fn = rng_run_fn

    def is_available(self) -> bool:
        return self.model is not None

    def synthesize(
        self,
        text: str,
        voice_ref_path: str,
        *,
        target_lang: str = "en",
        temperature: float = 0.45,
        exaggeration: float = 0.50,
        cfg_weight: float = 0.50,
        emo_ref_wav=None,
        emo_ref_sr=None,
        emo_alpha: float = 0.65,
        seed=None,
    ):
        if not self.is_available():
            raise BackendUnavailableError("Chatterbox model is not loaded")
        args = (self.model, self.tts_kind, text, voice_ref_path, target_lang, temperature, exaggeration, cfg_weight)
        if self._rng_run_fn is not None and seed is not None:
            wav = self._rng_run_fn(seed, self._synth_fn, *args)
        else:
            wav = self._synth_fn(*args)
        return wav, self.sample_rate


class IndexTTS25Backend:
    """Real IndexTTS-2.5 backend: dual-prompt (speaker + emotion reference).

    Not runnable on this CPU-only, no-GPU, no-weights machine. `is_available()`
    returns False here, and `synthesize()` raises `BackendUnavailableError`
    with install instructions (see `scripts/install_indextts2.sh`) rather than
    pretending to produce real audio.
    """

    name = "indextts25"

    def __init__(self, model_dir: str = "/models/indextts2", device: str = "cpu"):
        self.model_dir = model_dir
        self.device = device
        self._model = None
        self._import_error: Optional[Exception] = None

    def is_available(self) -> bool:
        if self._model is not None:
            return True
        try:
            import indextts  # noqa: F401
        except Exception as e:  # pragma: no cover - exercised only if the lib is present
            self._import_error = e
            return False
        return True

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            # Best-effort API shape per https://github.com/index-tts/index-tts
            # (README, read at plan time -- never verified by running it here).
            from indextts.infer import IndexTTS  # type: ignore
            self._model = IndexTTS(model_dir=self.model_dir, device=self.device)
        except Exception as e:
            raise BackendUnavailableError(
                "IndexTTS-2.5 is not installed/runnable here. "
                "Run scripts/install_indextts2.sh on a GPU box with internet "
                "access, then retry with --tts-backend indextts25. "
                f"Original import error: {e!r}"
            ) from e
        return self._model

    def synthesize(
        self,
        text: str,
        voice_ref_path: str,
        *,
        target_lang: str = "en",
        temperature: float = 0.45,
        exaggeration: float = 0.50,
        cfg_weight: float = 0.50,
        emo_ref_wav=None,
        emo_ref_sr=None,
        emo_alpha: float = 0.65,
        seed=None,
    ):
        model = self._load()  # raises BackendUnavailableError here, always, on this machine
        # Dual-prompt call, per NOTES.md section 2.2: speaker prompt is the
        # locked character reference WAV; emotion prompt is the actor's own
        # Korean line for this cue. Never verified against the real library.
        wav = model.infer(  # pragma: no cover - unreachable without the real package
            text=text,
            spk_audio_prompt=voice_ref_path,
            emo_audio_prompt=emo_ref_wav,
            emo_alpha=emo_alpha,
            seed=seed,
        )
        sr = getattr(model, "sr", 24000)
        return np.asarray(wav, dtype=np.float32), sr


class DryRunIndexTTS25Backend:
    """CPU plumbing stub. NEVER used outside tests / explicit opt-in.

    Returns deterministic silence of a plausible duration (estimated from
    text length) so the surrounding best-of-N / fallback / CLI code can be
    exercised end-to-end on CPU. Every call is logged as a stub so nobody
    mistakes this for a real listen.
    """

    name = "indextts25-dryrun"

    def __init__(self, sample_rate: int = 24000):
        self.sample_rate = sample_rate

    def is_available(self) -> bool:
        return True

    def synthesize(
        self,
        text: str,
        voice_ref_path: str,
        *,
        target_lang: str = "en",
        temperature: float = 0.45,
        exaggeration: float = 0.50,
        cfg_weight: float = 0.50,
        emo_ref_wav=None,
        emo_ref_sr=None,
        emo_alpha: float = 0.65,
        seed=None,
    ):
        logger.warning(
            "[INDEXTTS25-STUB] no real inference ran; returning placeholder "
            "silence for text=%r seed=%r. This is plumbing-only output, "
            "never a real take.", text, seed,
        )
        n_syllables = max(1, len(text.split()))
        dur_s = max(0.4, n_syllables / 3.3)
        n = int(round(dur_s * self.sample_rate))
        rng = np.random.default_rng(seed if seed is not None else 0)
        # Not literal zeros, so downstream trim_silence/back-ASR code paths
        # that assume non-degenerate audio don't choke in tests.
        wav = (rng.standard_normal(n).astype(np.float32)) * 1e-4
        return wav, self.sample_rate


def build_backend(name: str, **kwargs) -> TTSBackend:
    """Factory. `name` is the `--tts-backend` CLI value."""
    if name == "chatterbox":
        return ChatterboxBackend(**kwargs)
    if name == "indextts25":
        return IndexTTS25Backend(**kwargs)
    if name == "indextts25-dryrun":  # test/CPU-plumbing only, not a public CLI choice
        return DryRunIndexTTS25Backend(**kwargs)
    raise ValueError(f"Unknown TTS backend: {name!r}")


# --------------------------------------------------------------------------
# Best-of-N candidate selection (NOTES.md section 2, item 3: "Generate-N Rerank")
# --------------------------------------------------------------------------

@dataclasses.dataclass
class CandidateMetrics:
    """Per-candidate metrics the selector ranks on. Produced by the caller
    (layer_dub_pipeline.py reuses its existing back-ASR / timing / fingerprint
    code to fill these in -- this dataclass does not compute anything)."""

    candidate_id: str
    late_ms: float
    crosses_next: bool
    trunc_s: float
    word_overlap: float
    noun_ok: bool
    has_repetition: bool
    spk_cos_to_ref: Optional[float] = None
    other_char_cos: Optional[float] = None
    expr_score: Optional[float] = None  # 0-100, e.g. expression_metric.py; optional


def gate1_timing(m: CandidateMetrics) -> bool:
    return (not m.crosses_next) and (m.late_ms <= 150) and (m.trunc_s <= 0.05)


def gate2_back_asr(m: CandidateMetrics, min_overlap: float = 0.85) -> bool:
    return (m.word_overlap >= min_overlap) and m.noun_ok and (not m.has_repetition)


def gate3_identity(m: CandidateMetrics, min_cos: float = 0.72, min_margin: float = 0.10) -> bool:
    if m.spk_cos_to_ref is None:
        return True  # no fingerprint data available -> don't block on it
    if m.spk_cos_to_ref < min_cos:
        return False
    if m.other_char_cos is not None and (m.spk_cos_to_ref - m.other_char_cos) < min_margin:
        return False
    return True


def select_best_of_n(candidates: list[CandidateMetrics]) -> tuple[Optional[CandidateMetrics], str]:
    """Implements NOTES.md's 4-gate order:
      Gate 1 timing (hard) -> Gate 2 back-ASR -> Gate 3 identity -> Gate 4 expression rank.
    Returns (winner_or_None, reason). `winner is None` only when `candidates`
    is empty; the caller must then fall back to another backend entirely.
    """
    if not candidates:
        return None, "no_candidates"

    stages: list[str] = []

    g1 = [c for c in candidates if gate1_timing(c)]
    stages.append("gate1_timing" if g1 else "gate1_timing_all_failed")
    pool = g1 if g1 else candidates

    g2 = [c for c in pool if gate2_back_asr(c)]
    stages.append("gate2_back_asr" if g2 else "gate2_back_asr_all_failed")
    pool = g2 if g2 else pool

    g3 = [c for c in pool if gate3_identity(c)]
    stages.append("gate3_identity" if g3 else "gate3_identity_all_failed")
    pool = g3 if g3 else pool

    scored = [c for c in pool if c.expr_score is not None]
    if scored:
        winner = max(scored, key=lambda c: c.expr_score)
        stages.append("gate4_expression_rank")
        return winner, "+".join(stages)

    # No expression score available for anyone left in the pool (e.g. the
    # expression scorer model wasn't loaded): fall back to the best Gate1+2
    # take, preferring higher word_overlap, then lower late_ms -- same
    # tie-break spirit as the existing v3.5.3 `score_candidate_v32`.
    winner = min(pool, key=lambda c: (-(c.word_overlap), c.late_ms, c.trunc_s))
    stages.append("gate4_expression_unavailable_fallback_ranking")
    return winner, "+".join(stages)


# --------------------------------------------------------------------------
# Energy-envelope transfer (NOTES.md section 2, item 4)
# --------------------------------------------------------------------------

def energy_envelope_transfer(
    src_wav: np.ndarray,
    dub_wav: np.ndarray,
    strength: float = 0.65,
    n_frames: int = 32,
) -> np.ndarray:
    """Duration-preserving RMS envelope match: nudges `dub_wav`'s loudness
    contour toward `src_wav`'s, with zero time-stretch and zero pitch-shift.
    `dub_wav` keeps its own length; `src_wav`'s envelope is resampled (in
    frame-index space, not time) onto it.

    This is the one real, runnable-on-CPU piece of the v3.6 plan, so it has
    a real (non-mocked) unit test against synthetic sine waves.
    """
    if dub_wav.size == 0:
        return dub_wav
    if src_wav.size == 0:
        return dub_wav
    strength = float(np.clip(strength, 0.0, 1.0))

    def frame_rms_db(x: np.ndarray, n: int) -> np.ndarray:
        edges = np.linspace(0, len(x), n + 1).astype(int)
        out = np.zeros(n, dtype=np.float64)
        for i in range(n):
            seg = x[edges[i]:edges[i + 1]]
            rms = np.sqrt(np.mean(seg.astype(np.float64) ** 2)) if seg.size else 0.0
            out[i] = 20.0 * np.log10(max(rms, 1e-7))
        return out

    src_env = frame_rms_db(src_wav, n_frames)
    dub_env = frame_rms_db(dub_wav, n_frames)
    delta_db = src_env - dub_env  # per-frame gain adjustment, in dB

    # Upsample the per-frame delta to per-sample via linear interpolation
    # over sample index (not time), so duration is untouched.
    frame_centers = (np.arange(n_frames) + 0.5) * (len(dub_wav) / n_frames)
    sample_idx = np.arange(len(dub_wav))
    delta_db_per_sample = np.interp(sample_idx, frame_centers, delta_db)
    gain = 10.0 ** ((delta_db_per_sample * strength) / 20.0)

    out = dub_wav.astype(np.float64) * gain
    # Safety clip to avoid the envelope match clipping the signal.
    peak = np.max(np.abs(out)) if out.size else 0.0
    if peak > 0.98:
        out = out * (0.98 / peak)
    return out.astype(np.float32)
