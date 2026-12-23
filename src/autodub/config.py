"""Runtime configuration loaded from env vars, CLI flags, and the Web UI."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


SyncMode = Literal["natural", "exact"]
TTSBackendName = Literal["chatterbox", "indextts2", "edge", "stub"]
TranslatorName = Literal["llm", "nllb", "stub"]
DeviceName = Literal["auto", "cuda", "cpu"]
BackendProfile = Literal["auto", "stub"]
LipSyncName = Literal["none", "musetalk", "latentsync", "stub"]
LoudnessMode = Literal["match", "fixed"]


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

    source_lang: str = "ko"
    target_lang: str = "en"
    sync_mode: SyncMode = "natural"
    tts: TTSBackendName = "chatterbox"
    translator: TranslatorName = "llm"
    lipsync: LipSyncName = "musetalk"

    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_timeout_s: float = 60.0

    hf_token: str = Field(default="", validation_alias="HF_TOKEN")

    whisper_model: str = "large-v3-turbo"
    nllb_model: str = "facebook/nllb-200-distilled-600M"
    demucs_model: str = "htdemucs"

    min_gap_ms: int = 150
    same_speaker_gap_ms: int = 40
    max_stretch_pct: float = 8.0
    allow_hard_stretch: bool = False
    smooth_stretch_max: float = 1.08
    cautious_stretch_max: float = 1.08
    max_rewrite_attempts: int = 3
    max_borrow_ms: int = 1200
    words_per_second: float = 2.5
    pause_split_s: float = 1.0

    preserve_ambient_bed: bool = True
    preserve_bg_vocals: bool = True
    fg_snr_db: float = 8.0
    bg_speech_snr_db: float = 3.0
    asr_min_logprob: float = -1.0
    asr_max_no_speech: float = 0.45
    asr_max_compression: float = 2.4
    subtitle_first: bool = True
    cinema_blend: bool = True
    cinema_fade_ms: int = 40
    chunk_seconds: float = 300.0
    chunk_workers: int = 1
    vocal_duck_db: float = 22.0
    vocal_fade_ms: int = 80

    duck_db: float = 8.0
    fg_intelligibility_floor_db: float = -22.0
    bg_intelligibility_floor_db: float = -30.0
    fg_smr_db: float = 6.0
    bg_smr_db: float = 1.5
    loudness_mode: LoudnessMode = "match"
    loudness_lufs: float = -23.0
    sample_rate: int = 44100

    chatterbox_exaggeration: float = 0.5
    chatterbox_cfg: float = 0.5
    edge_voice: str = "en-US-JennyNeural"
    use_line_emotion_ref: bool = True
    indextts_model_dir: Path = Path("./models/indextts2")
    indextts_cfg_path: str = ""
    indextts_fp16: bool = True
    musetalk_dir: Path = Path("./models/musetalk")
    latentsync_dir: Path = Path("./models/latentsync")
    lipsync_half: bool = True
    lipsync_batch_size: int = 16
    min_face_px: int = 80
    min_av_sync: float = 0.25
    lipsync_blend_frames: int = 4
    gpu_hourly_usd: float = 0.39
    auto_stop_pod: bool = False
    use_subtitles: bool = True
    subtitle_path: Path | None = None

    host: str = "0.0.0.0"
    port: int = 7860

    @property
    def keep_ambient_bed(self) -> bool:
        return bool(self.preserve_ambient_bed and self.preserve_bg_vocals)


def get_settings(**overrides: object) -> Settings:
    settings = Settings()
    if overrides:
        settings = settings.model_copy(update={k: v for k, v in overrides.items() if v is not None})
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    return settings
