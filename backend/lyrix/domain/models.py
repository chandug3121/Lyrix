"""Job lifecycle enums and the two database tables, ``Song`` and ``Parody``.

A ``Song`` is one prepared song (fetch, separate, analyse). A ``Parody``
is one set of lyrics rendered over a prepared song (align, guide,
convert, mix). Both carry the job state the UI polls: ``status``,
``stage``, ``progress`` (0 to 100) and ``error``, a message written for
the user.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from sqlalchemy import JSON, Column
from sqlmodel import Field, SQLModel


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"

    @property
    def finished(self) -> bool:
        return self in (JobStatus.DONE, JobStatus.FAILED)


class StageName(str, Enum):
    # Song preparation (once per song)
    FETCH = "fetch"
    SEPARATE = "separate"
    ANALYSE = "analyse"
    # Parody rendering (once per set of lyrics)
    ALIGN = "align"
    GUIDE = "guide"
    CONVERT = "convert"
    MIX = "mix"


SONG_STAGES = (StageName.FETCH, StageName.SEPARATE, StageName.ANALYSE)
PARODY_STAGES = (StageName.ALIGN, StageName.GUIDE, StageName.CONVERT, StageName.MIX)


class SourceKind(str, Enum):
    UPLOAD = "upload"
    YOUTUBE = "youtube"


def new_id() -> str:
    return uuid.uuid4().hex


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class _JobRecord(SQLModel):
    """Columns shared by both tables."""

    id: str = Field(default_factory=new_id, primary_key=True, max_length=32)
    status: JobStatus = Field(default=JobStatus.QUEUED, index=True)
    stage: StageName | None = None
    progress: float = 0.0
    error: str | None = None
    created_at: datetime = Field(default_factory=utcnow, index=True)
    started_at: datetime | None = None
    finished_at: datetime | None = None


class Song(_JobRecord, table=True):
    source_kind: SourceKind
    source_ref: str = Field(max_length=500)  # upload file name or YouTube URL
    title: str | None = Field(default=None, max_length=300)
    duration_s: float | None = None
    phrase_count: int | None = None


class Parody(_JobRecord, table=True):
    song_id: str = Field(foreign_key="song.id", index=True, max_length=32)
    lyrics: str
    pitch_shift: float = 0.0
    vocal_gain_db: float = 0.0
    timings: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
