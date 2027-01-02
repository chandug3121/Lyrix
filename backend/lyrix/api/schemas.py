"""Request and response bodies for the REST API (all under ``/api``)."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator, model_validator

from ..domain.models import JobStatus, StageName

MAX_LYRICS_CHARS = 5000
MAX_LYRIC_LINES = 200
MAX_PITCH_SHIFT = 12.0
MAX_VOCAL_GAIN_DB = 12.0


class SongCreated(BaseModel):
    song_id: str
    status: JobStatus
    queue_position: int


class PhraseOut(BaseModel):
    index: int
    start: float
    end: float


class PhraseIn(BaseModel):
    start: float = Field(allow_inf_nan=False)
    end: float = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def _ordered(self) -> "PhraseIn":
        if self.start < 0 or self.end <= self.start:
            raise ValueError("Each phrase must end after it starts.")
        return self


class PhrasesRequest(BaseModel):
    phrases: list[PhraseIn] = Field(max_length=5000)


class PhrasesOut(BaseModel):
    phrases: list[PhraseOut]
    phrases_edited: bool


class SongOut(BaseModel):
    song_id: str
    status: JobStatus
    stage: StageName | None
    progress: float
    title: str | None
    duration: float | None
    phrase_count: int | None
    phrases: list[PhraseOut]
    phrases_edited: bool = False
    queue_position: int | None = None
    error: str | None


class PlanRequest(BaseModel):
    lyrics: str

    @field_validator("lyrics")
    @classmethod
    def _lyrics(cls, v: str) -> str:
        v = v.replace("\r\n", "\n").strip()
        if not v:
            raise ValueError("Please type your lyrics first.")
        if len(v) > MAX_LYRICS_CHARS:
            raise ValueError(f"Lyrics are too long. Please keep them under {MAX_LYRICS_CHARS} characters.")
        if sum(1 for line in v.splitlines() if line.strip()) > MAX_LYRIC_LINES:
            raise ValueError(f"Please use at most {MAX_LYRIC_LINES} lines of lyrics.")
        return v


class PlannedLineOut(BaseModel):
    text: str
    start: float
    end: float
    stamped: bool = Field(description="True when the line starts with a [mm:ss] timestamp.")


class PlanOut(BaseModel):
    lines: list[PlannedLineOut] = Field(description="One per lyric line, in the order they were typed.")


class ParodyRequest(PlanRequest):
    pitch_shift: float = 0.0
    vocal_gain_db: float = 0.0

    @field_validator("pitch_shift")
    @classmethod
    def _pitch(cls, v: float) -> float:
        if not -MAX_PITCH_SHIFT <= v <= MAX_PITCH_SHIFT:
            raise ValueError("Pitch shift must be between -12 and 12 semitones.")
        return v

    @field_validator("vocal_gain_db")
    @classmethod
    def _gain(cls, v: float) -> float:
        if not -MAX_VOCAL_GAIN_DB <= v <= MAX_VOCAL_GAIN_DB:
            raise ValueError("Vocal volume must be between -12 and 12 dB.")
        return v


class ParodyCreated(BaseModel):
    parody_id: str
    status: JobStatus
    queue_position: int = Field(description="Jobs ahead of this one (0 = next or running).")


class ParodyOut(BaseModel):
    parody_id: str
    song_id: str
    status: JobStatus
    stage: StageName | None
    progress: float
    queue_position: int | None = None
    eta_seconds: int | None
    timings: dict[str, float]
    error: str | None
    download_url: str | None


class SiteOut(BaseModel):
    contact_email: str | None = Field(description="Where to send takedown requests; null if not set up.")
    retention_hours: int


class HealthOut(BaseModel):
    gpu: bool
    models_loaded: bool
    queue_length: int
