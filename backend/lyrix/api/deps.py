"""``Services``: everything the routes need, built once in ``main.py``.

Routes get it through the ``services`` FastAPI dependency, so tests can
hand the app a ``Services`` made of fakes.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable

from fastapi import Request

from ..config import Settings
from ..domain.values import AudioClip
from ..engines.registry import ModelRegistry, WarmUpReport
from ..jobs.queue import GpuWorker, JobQueue
from ..storage.files import Cleaner, FileStore
from ..storage.repository import Database, ParodyRepository, SongRepository
from .limits import RateLimiter

log = logging.getLogger(__name__)

Mp3Encoder = Callable[[Path, Path], Path]

DEFAULT_PARODY_SECONDS = 120.0  # ETA guess until a parody has finished


def encode_mp3(src: Path, dst: Path) -> Path:
    tmp = dst.with_name(dst.stem + ".part" + dst.suffix)
    AudioClip.load(src).save(tmp)
    tmp.replace(dst)
    return dst


@lru_cache
def cuda_available() -> bool:
    try:
        import torch  # heavy: imported only when /api/health is asked
    except Exception:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


@dataclass
class Services:
    settings: Settings
    db: Database
    songs: SongRepository
    parodies: ParodyRepository
    files: FileStore
    queue: JobQueue
    worker: GpuWorker
    cleaner: Cleaner
    registry: ModelRegistry | None = None
    encode_mp3: Mp3Encoder = encode_mp3
    gpu_check: Callable[[], bool] = cuda_available
    warm_up: WarmUpReport | None = field(default=None)
    encode_lock: threading.Lock = field(default_factory=threading.Lock)  # one MP3 encode at a time
    song_limit: RateLimiter = field(init=False)
    parody_limit: RateLimiter = field(init=False)

    def __post_init__(self) -> None:
        self.song_limit = RateLimiter(self.settings.songs_per_hour, "songs")
        self.parody_limit = RateLimiter(self.settings.parodies_per_hour, "parodies")

    def jobs_ahead(self, job_id: str) -> int | None:
        """Jobs that will run before this one, counting the one running now;
        None when the job isn't waiting in the queue."""
        pos = self.queue.position(job_id)
        if pos is None:
            return None
        current = self.worker.current
        return pos - 1 + (1 if current is not None and current.id != job_id else 0)

    def typical_parody_seconds(self) -> float:
        totals = [sum(t.values()) for t in self.parodies.done_timings() if t]
        return sum(totals) / len(totals) if totals else DEFAULT_PARODY_SECONDS


def services(request: Request) -> Services:
    return request.app.state.services
