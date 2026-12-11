"""Job lifecycle enums shared by songs and parodies.

The database tables (``Song``, ``Parody``) are added with the storage layer.
"""

from __future__ import annotations

from enum import Enum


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
