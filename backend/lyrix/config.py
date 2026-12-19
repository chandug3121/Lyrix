"""Runtime settings, read from environment variables prefixed with ``LYRIX_``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LYRIX_", env_file=".env", extra="ignore")

    data_dir: Path = Path("./data")
    device: Literal["cuda", "cpu"] = "cuda"

    # Input limits
    max_song_seconds: int = Field(300, ge=10, le=900)
    max_upload_mb: int = Field(50, ge=1, le=500)

    # Engines
    tts_engine: Literal["edge", "mms"] = "edge"
    seedvc_steps: int = Field(25, ge=4, le=100)
    seedvc_dir: Path | None = None  # a checkout of github.com/Plachtaa/seed-vc
    seedvc_mode: Literal["inprocess", "subprocess"] = "inprocess"
    seedvc_python: str | None = None  # interpreter for subprocess mode (its own venv)
    seedvc_cfg_rate: float = Field(0.7, ge=0.0, le=1.0)
    seedvc_fp16: bool = True
    seedvc_timeout: int = Field(600, ge=30)

    # Housekeeping
    retention_hours: int = Field(24, ge=1)

    # Browser origins allowed to call the API from another site, e.g. the
    # Netlify frontend: LYRIX_CORS_ORIGINS='["https://lyrix.netlify.app"]'.
    # Empty (the default) means same-origin only, as with the Vite dev proxy.
    cors_origins: list[str] = []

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
