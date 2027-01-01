"""Runtime configuration loaded from env vars, CLI flags, and the Web UI."""

from __future__ import annotations

from autodub.languages import DEFAULT_SOURCE_LANG, DEFAULT_TARGET_LANG
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


SyncMode = Literal["natural", "exact"]
LateLinePolicy = Literal["strict", "legacy"]
TTSBackendName = Literal["chatterbox", "chatterbox-turbo", "indextts2", "edge", "stub"]
TranslatorName = Literal["llm", "nllb", "stub"]
DeviceName = Literal["auto", "cuda", "cpu"]
BackendProfile = Literal["auto", "stub"]
LoudnessMode = Literal["match", "fixed"]
VerifyTtsMode = Literal["off", "suspect", "all"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AUTODUB_",
        env_file=".env",
        extra="ignore",
    )

    device: DeviceName = "auto"
    data_dir: Path = Path("./data")
    models_dir: Path = Path("./models")
    media_root: Path = Path("./data")
    backend: BackendProfile = "auto"
    api_token: str = ""

    source_lang: str = DEFAULT_SOURCE_LANG
    target_lang: str = DEFAULT_TARGET_LANG
    sync_mode: SyncMode = "natural"
    tts: TTSBackendName = "chatterbox"
    translator: TranslatorName = "nllb"
    one_shot_llm: bool = False
    # None / "auto" = verify automatically when target-language subtitles are missing.
    # True = always verify. False = explicit --no-llm-verify opt-out.
    llm_verify: Optional[bool] = None
    audio_only: bool = False
    verify_tts_intelligibility: VerifyTtsMode = "suspect"

    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct"
    llm_4bit: bool = True
    llm_timeout_s: float = 60.0
    context_translate: bool = True
    glossary_path: Path | None = None
    crosscheck_subtitles: bool = True
    crosscheck_model: str = "sentence-transformers/LaBSE"
    crosscheck_min_similarity: float = 0.30
    # Off by default: low-similarity cues stay locked; the report still flags them.
    crosscheck_unlock_subtitles: bool = False

    hf_token: str = Field(default="", validation_alias="HF_TOKEN")

    whisper_model: str = "large-v3-turbo"
    nllb_model: str = "facebook/nllb-200-distilled-600M"
    demucs_model: str = "htdemucs"

    min_gap_ms: int = 150
    same_speaker_gap_ms: int = 40
    max_stretch_pct: float = 0.0
    allow_hard_stretch: bool = False
    max_rewrite_attempts: int = 3
    dialogue_pitch_semitones: float = 0.0
    dialogue_variants: bool = True
    max_variant_synths: int = 2
    max_borrow_ms: int = 1200
    max_borrow_before_ms: int = 0
    max_borrow_after_ms: int = 350
    # Ported from layer_pipeline's late_line_fix.py (ISSUES.md items 43/48/50/51/69) via
    # sync/engine.py's SyncConfig.late_tolerance_ms: a placed line's own end may never run more
    # than this many ms past its own source-audio end, except when it legitimately borrowed
    # adjacent silence under mode="natural" (see SyncConfig's docstring comment for the full
    # reasoning on that exemption). Not the same measurement as min_gap_ms above -- see the same
    # docstring comment for why the two should never be conflated despite both defaulting to 150.
    late_tolerance_ms: int = 150
    late_line_policy: LateLinePolicy = "strict"
    words_per_second: float = 2.5
    length_from_original: bool = True
    scene_cut_avoid: bool = True
    scene_cut_threshold: float = 0.4
    # Voice-identity registry match threshold (audio/voice_identity.py, replaces VoiceBank's old
    # hard-coded threshold=0.94). NOT YET RECALIBRATED: ported from layer_pipeline's MATCH_COS,
    # itself calibrated against a different WavLM model + show data. A real recalibration pass
    # against this repo's own voice samples is required before trusting this value in production
    # (see audio/voice_identity.py's module docstring).
    voice_identity_match_cos: float = 0.82
    # Phase B (unification plan): run the post-TTS voice-identity retry loop
    # (tts/identity_gate.py) on Stage 5's chosen takes. Requires torch/transformers for the
    # WavLM-SV embedding; silently skipped (logged once) when those aren't available, same as
    # the registry match in stages/speakers.py already does.
    verify_tts_voice_identity: bool = True
    neural_gender: bool = True
    neural_gender_model: str = "alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech"
    face_gender: bool = True
    age_estimation: bool = True
    neural_age_model: str = ""
    whisper_draft: bool = False
    frame_snap: bool = True
    pause_split_s: float = 0.9
    vad_pad_s: float = 0.35
    vad_search_s: float = 0.70
    # Unification plan section 1.1 / ISSUES.md item 44 (discovery/background_speech.py): re-ASR
    # the unsubtitled vocal regions align_segments_to_vocals already finds and promote the ones
    # that pass quality gates into real, dubbed background-speech dialogue lines. Off by default
    # -- it loads a second ASR model pass purely for this -- so opting in costs real time/VRAM.
    discover_background_speech: bool = False
    internal_pause_s: float = 0.25
    bleed_suppress: bool = True
    envelope_transfer: bool = True

    preserve_ambient_bed: bool = True
    preserve_bg_vocals: bool = True
    fg_snr_db: float = 8.0
    bg_speech_snr_db: float = 3.0
    asr_min_logprob: float = -1.2
    asr_max_no_speech: float = 0.65
    asr_max_compression: float = 2.4
    subtitle_first: bool = True
    cinema_blend: bool = False
    cinema_fade_ms: int = 40
    chunk_seconds: float = 300.0
    chunk_workers: int = 1
    vocal_fade_ms: int = 80

    duck_db: float = 4.5
    max_duck_db: float = 8.0
    dialogue_anchor: bool = True
    dialogue_anchor_db: float = -20.0
    dialogue_anchor_max_lift_db: float = 6.0
    fg_intelligibility_floor_db: float = -22.0
    bg_intelligibility_floor_db: float = -30.0
    fg_smr_db: float = 10.5
    bg_smr_db: float = 4.0
    duck_attack_ms: float = 100.0
    duck_release_ms: float = 400.0
    duck_hold_ms: float = 90.0
    bg_below_fg_db: float = 8.5
    tts_guard_retries: int = 2
    tts_silence_fade_ms: float = 20.0
    qa_repair: bool = True
    loudness_mode: LoudnessMode = "match"
    loudness_lufs: float = -23.0
    sample_rate: int = 44100

    chatterbox_exaggeration: float = 0.5
    chatterbox_cfg: float = 0.5
    turbo_paralinguistics: bool = False
    # Empty = pick from languages.EDGE_VOICES by target_lang; set to override.
    edge_voice: str = ""
    use_line_emotion_ref: bool = True
    hybrid_expressive: bool = True
    indextts_model_dir: Path = Path("./models/indextts2")
    indextts_cfg_path: str = ""
    indextts_fp16: bool = True
    tts_workers: str = "auto"
    retry_attempts: int = 3
    ffmpeg_timeout_s: float = 28800.0
    retry_backoff_s: float = 0.35
    tts_retry_attempts: int = 4
    gpu_hourly_usd: float = 0.39
    auto_stop_pod: bool = False
    use_subtitles: bool = True
    subtitle_path: Path | None = None
    speaker_overrides: Path | None = None

    host: str = "127.0.0.1"
    port: int = 7860

    @field_validator("tts", mode="before")
    @classmethod
    def _coerce_tts(cls, value: object) -> str:
        return normalize_tts_name(value)

    @field_validator("llm_verify", mode="before")
    @classmethod
    def _coerce_llm_verify(cls, value: object) -> bool | None:
        return coerce_llm_verify(value)

    @field_validator("verify_tts_intelligibility", mode="before")
    @classmethod
    def _coerce_verify_tts(cls, value: object) -> str:
        if value is None or value is True:
            return "suspect" if value is None else "all"
        if value is False:
            return "off"
        text = str(value).strip().lower()
        aliases = {
            "off": "off",
            "none": "off",
            "false": "off",
            "0": "off",
            "no": "off",
            "suspect": "suspect",
            "auto": "suspect",
            "all": "all",
            "always": "all",
            "on": "all",
            "true": "all",
            "1": "all",
        }
        if text not in aliases:
            raise ValueError("verify_tts_intelligibility must be off | suspect | all")
        return aliases[text]

    @field_validator("tts_workers", mode="before")
    @classmethod
    def _coerce_workers(cls, value: object) -> str:
        from autodub.gpu import parse_worker_setting

        return parse_worker_setting(value)

    @model_validator(mode="after")
    def _openai_env_fallbacks(self) -> "Settings":
        import os

        if not (self.llm_base_url or "").strip():
            # Remote OpenAI-compatible servers are opt-in. Leave blank to run locally.
            alt = os.environ.get("AUTODUB_LLM_BASE_URL") or ""
            if alt:
                self.llm_base_url = alt
        if not (self.llm_api_key or "").strip():
            env_key = os.environ.get("OPENAI_API_KEY", "") or os.environ.get("AUTODUB_LLM_API_KEY", "")
            if _env_key_may_go_to(self.llm_base_url):
                self.llm_api_key = env_key
            elif env_key:
                _warn_env_key_not_used(self.llm_base_url)
        env_model = (os.environ.get("AUTODUB_LLM_MODEL") or "").strip()
        if env_model:
            self.llm_model = env_model
        elif not (self.llm_model or "").strip():
            self.llm_model = "Qwen/Qwen2.5-7B-Instruct"
        env_4bit = (os.environ.get("AUTODUB_LLM_4BIT") or "").strip().lower()
        if env_4bit in {"0", "false", "no", "off"}:
            self.llm_4bit = False
        elif env_4bit in {"1", "true", "yes", "on"}:
            self.llm_4bit = True
        if self.one_shot_llm and self.translator == "nllb":
            self.translator = "llm"
        return self

    @property
    def keep_ambient_bed(self) -> bool:
        return bool(self.preserve_ambient_bed and self.preserve_bg_vocals)


_WARNED_ENV_KEY_URLS: set[str] = set()


def _warn_env_key_not_used(base_url: str) -> None:
    """Say once per URL why a configured key is not sent, instead of failing later with a bare 401."""
    import logging

    if base_url in _WARNED_ENV_KEY_URLS:
        return
    _WARNED_ENV_KEY_URLS.add(base_url)
    logging.getLogger(__name__).warning(
        "OPENAI_API_KEY / AUTODUB_LLM_API_KEY is set but is not sent to %s (it is only used for the default "
        "endpoint, AUTODUB_LLM_BASE_URL or api.openai.com). Set llm_api_key (--llm-api-key on the CLI) for this endpoint.",
        base_url,
    )


def _env_key_may_go_to(base_url: str) -> bool:
    """The environment's API key is only attached to the endpoint it was set up for.

    That is no URL (the default), the URL from AUTODUB_LLM_BASE_URL, or OpenAI itself. Any other URL needs
    its own key, so re-validating settings can never hand the server's key to someone else's host.
    """
    import os
    from urllib.parse import urlparse

    url = (base_url or "").strip().rstrip("/")
    if not url:
        return True
    if url == (os.environ.get("AUTODUB_LLM_BASE_URL") or "").strip().rstrip("/"):
        return True
    return (urlparse(url).hostname or "").lower() == "api.openai.com"


def coerce_llm_verify(value: object) -> bool | None:
    """Accept bool JSON/CLI flags plus auto/true/false strings from Web and env."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"", "auto", "none", "default"}:
        return None
    if text in {"true", "1", "yes", "on", "always"}:
        return True
    if text in {"false", "0", "no", "off"}:
        return False
    raise ValueError("llm_verify must be auto | true | false")


def normalize_tts_name(value: object) -> str:
    text = str(value or "chatterbox").strip().lower().replace("_", "-")
    aliases = {
        "chatterbox-turbo": "chatterbox-turbo",
        "chatterboxturbo": "chatterbox-turbo",
        "turbo": "chatterbox-turbo",
        "chatterbox-tts-turbo": "chatterbox-turbo",
    }
    return aliases.get(text, text or "chatterbox")


def apply_settings_overrides(settings: Settings, overrides: dict[str, object]) -> Settings:
    """Merge overrides through Pydantic validation so invalid enums fail cleanly."""
    cleaned = {k: v for k, v in overrides.items() if v is not None}
    if not cleaned:
        return settings
    unknown = sorted(set(cleaned) - set(Settings.model_fields))
    if unknown:
        # extra="ignore" would silently drop these — a mistyped override key must warn
        import logging

        logging.getLogger(__name__).warning(
            "Ignoring unknown Settings override keys: %s", ", ".join(unknown)
        )
    if "tts" in cleaned:
        cleaned["tts"] = normalize_tts_name(cleaned["tts"])
    if "llm_verify" in cleaned:
        cleaned["llm_verify"] = coerce_llm_verify(cleaned["llm_verify"])
    if "verify_tts_intelligibility" in cleaned:
        cleaned["verify_tts_intelligibility"] = Settings._coerce_verify_tts(cleaned["verify_tts_intelligibility"])
    if "tts_workers" in cleaned:
        cleaned["tts_workers"] = Settings._coerce_workers(cleaned["tts_workers"])
    payload = settings.model_dump()
    payload.update(cleaned)
    validated = Settings.model_validate(payload)
    if validated.one_shot_llm and validated.translator == "nllb":
        payload = validated.model_dump()
        payload["translator"] = "llm"
        validated = Settings.model_validate(payload)
    return validated


def get_settings(**overrides: object) -> Settings:
    settings = Settings()
    if overrides:
        settings = apply_settings_overrides(settings, overrides)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    return settings
