"""Runtime settings, read from environment variables prefixed with ``LYRIX_``."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


SpeedProfile = Literal["fast", "balanced", "quality"]

# What each ``LYRIX_SPEED`` profile sets. A value given explicitly (an
# environment variable or a constructor argument) always wins over the
# profile. "balanced" matches the defaults the design doc budgets for.
SPEED_PROFILES: dict[str, dict[str, object]] = {
    "fast": {"seedvc_steps": 10, "demucs_shifts": 0, "demucs_overlap": 0.1, "whisper_model": "small"},
    "balanced": {"seedvc_steps": 25, "demucs_shifts": 0, "demucs_overlap": 0.25, "whisper_model": "large-v3"},
    "quality": {"seedvc_steps": 40, "demucs_shifts": 1, "demucs_overlap": 0.25, "whisper_model": "large-v3"},
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LYRIX_", env_file=".env", extra="ignore")

    data_dir: Path = Path("./data")
    device: Literal["cuda", "cpu"] = "cuda"

    # Input limits
    max_song_seconds: int = Field(300, ge=10, le=900)
    max_upload_mb: int = Field(50, ge=1, le=500)

    # Speed vs quality: fills in the engine knobs below that aren't set explicitly
    speed: SpeedProfile = "balanced"

    # Engines
    tts_engine: Literal["edge", "mms"] = "edge"
    tts_workers: int = Field(4, ge=1, le=16)  # lines spoken at once (edge-tts is network bound)
    demucs_model: str = "htdemucs"
    demucs_shifts: int = Field(0, ge=0, le=10)  # random shifts averaged: better, but each one is a full extra pass
    demucs_overlap: float = Field(0.25, ge=0.0, lt=1.0)
    demucs_segment: float | None = Field(None, gt=0)  # seconds per chunk; lower it if the GPU runs out of memory
    seedvc_steps: int = Field(25, ge=4, le=100)
    seedvc_dir: Path | None = None  # a checkout of github.com/Plachtaa/seed-vc
    seedvc_mode: Literal["inprocess", "subprocess"] = "inprocess"
    seedvc_python: str | None = None  # interpreter for subprocess mode (its own venv)
    seedvc_cfg_rate: float = Field(0.7, ge=0.0, le=1.0)
    seedvc_fp16: bool = True
    seedvc_timeout: int = Field(600, ge=30)

    # Word-level timing with WhisperX (song preparation only). Off, or
    # whisperx not installed: phrases come from loudness alone.
    word_timing: bool = True
    whisper_model: str = "large-v3"
    whisper_compute_type: str | None = None  # None: float16 on cuda, int8 on cpu
    whisper_batch_size: int = Field(8, ge=1, le=64)  # lower it if transcription runs out of GPU memory
    whisper_align_model: str | None = None  # None: WhisperX's Telugu wav2vec2 model

    # Housekeeping
    retention_hours: int = Field(24, ge=1)

    # Fair use: jobs one visitor (IP address) may start per hour; 0 = no limit.
    songs_per_hour: int = Field(10, ge=0)
    parodies_per_hour: int = Field(20, ge=0)
    # Reverse proxies in front of the API that add to X-Forwarded-For. Too low
    # and every visitor shares one limit; too high and a visitor can dodge it.
    trusted_proxies: int = Field(0, ge=0, le=5)

    # Shown on the takedown page for people whose song or voice was used.
    contact_email: str | None = None

    # Browser origins allowed to call the API from another site, e.g. the
    # Netlify frontend: LYRIX_CORS_ORIGINS='["https://lyrix.netlify.app"]'.
    # Empty (the default) means same-origin only, as with the Vite dev proxy.
    cors_origins: list[str] = []

    @field_validator("contact_email")
    @classmethod
    def _contact_email(cls, v: str | None) -> str | None:
        v = (v or "").strip()
        if not v:
            return None
        if not re.fullmatch(r"[^\s@<>?&]+@[^\s@<>?&]+\.[^\s@<>?&]+", v):
            raise ValueError("LYRIX_CONTACT_EMAIL must be an email address")
        return v

    @model_validator(mode="after")
    def _apply_speed_profile(self) -> "Settings":
        for name, value in SPEED_PROFILES[self.speed].items():
            if name not in self.model_fields_set:
                setattr(self, name, value)
        return self

    @property
    def songs_dir(self) -> Path:
        return self.data_dir / "songs"

    @property
    def parodies_dir(self) -> Path:
        return self.data_dir / "parodies"

    @property
    def database_url(self) -> str:
        return f"sqlite:///{self.data_dir / 'lyrix.db'}"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
