"""``FileStore``: where each job's files live, and the hourly cleanup.

::

    data/
      songs/{song_id}/     source.*, song.wav, vocals.wav, instrumental.wav,
                           phrases.json, melody.npy, reference.wav,
                           instrumental.mp3, vocals.mp3 (made when first played)
      parodies/{id}/       lines.json, guide.wav, new_vocals.wav, parody.mp3

Finished jobs (folder and database row) are deleted ``retention_hours``
after they were created. A job that is still queued or running is never
touched, and a song stays as long as one of its parodies does.
"""

from __future__ import annotations

import logging
import re
import shutil
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Iterable

from ..config import Settings
from ..domain.models import utcnow
from ..stages.mix import PARODY_FILE
from ..stages.separate import INSTRUMENTAL_FILE, VOCALS_FILE

log = logging.getLogger(__name__)

INSTRUMENTAL_MP3 = "instrumental.mp3"
VOCALS_MP3 = "vocals.mp3"
_ID = re.compile(r"^[0-9a-f]{32}$")


class FileStore:
    def __init__(self, settings: Settings) -> None:
        self.songs_root = settings.songs_dir
        self.parodies_root = settings.parodies_dir

    @staticmethod
    def _checked(id: str) -> str:
        if not _ID.match(id):  # ids come from URLs: never let one escape the data folder
            raise ValueError(f"bad job id {id!r}")
        return id

    def song_dir(self, id: str) -> Path:
        return self.songs_root / self._checked(id)

    def parody_dir(self, id: str) -> Path:
        return self.parodies_root / self._checked(id)

    def instrumental_wav(self, song_id: str) -> Path:
        return self.song_dir(song_id) / INSTRUMENTAL_FILE

    def instrumental_mp3(self, song_id: str) -> Path:
        return self.song_dir(song_id) / INSTRUMENTAL_MP3

    def vocals_wav(self, song_id: str) -> Path:
        return self.song_dir(song_id) / VOCALS_FILE

    def vocals_mp3(self, song_id: str) -> Path:
        return self.song_dir(song_id) / VOCALS_MP3

    def parody_mp3(self, parody_id: str) -> Path:
        return self.parody_dir(parody_id) / PARODY_FILE

    @staticmethod
    def remove(folder: Path) -> list[str]:
        """Delete one job folder; returns ``[id]`` if it existed."""
        if not folder.is_dir():
            return []
        try:
            shutil.rmtree(folder)
        except OSError:
            log.exception("could not delete %s", folder)
            return []
        return [folder.name]

    def purge_older_than(
        self, max_age: timedelta, keep: Iterable[str] = (), now: float | None = None
    ) -> list[str]:
        """Delete job folders last changed more than ``max_age`` ago, except
        the ids in ``keep``. Returns the ids of the folders removed."""
        cutoff = (now if now is not None else time.time()) - max_age.total_seconds()
        keep = set(keep)
        removed: list[str] = []
        for root in (self.songs_root, self.parodies_root):
            if not root.is_dir():
                continue
            for folder in root.iterdir():
                if not folder.is_dir() or folder.name in keep:
                    continue
                try:
                    if folder.stat().st_mtime >= cutoff:
                        continue
                    shutil.rmtree(folder)
                    removed.append(folder.name)
                except OSError:
                    log.exception("could not delete %s", folder)
        return removed


@dataclass
class CleanupReport:
    folders: list[str] = field(default_factory=list)
    songs: int = 0
    parodies: int = 0


class Cleaner:
    """Deletes expired job folders and rows. ``start()`` runs it hourly."""

    def __init__(
        self,
        files: FileStore,
        songs,  # SongRepository
        parodies,  # ParodyRepository
        retention: timedelta,
        interval_seconds: float = 3600.0,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self.files = files
        self.songs = songs
        self.parodies = parodies
        self.retention = retention
        self.interval_seconds = interval_seconds
        self.clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def run_once(self) -> CleanupReport:
        """Delete finished jobs created before the retention cutoff (rows and
        folders), then any stray folder that has no row and is just as old.
        A song stays while any of its parodies stays."""
        cutoff = self.clock() - self.retention
        report = CleanupReport()
        old_parodies = {p.id for p in self.parodies.finished_before(cutoff)}
        old_songs = [
            s.id
            for s in self.songs.finished_before(cutoff)
            if all(p.id in old_parodies for p in self.parodies.for_song(s.id))
        ]
        report.parodies = self.parodies.delete(sorted(old_parodies))
        report.songs = self.songs.delete(old_songs)
        for pid in old_parodies:
            report.folders += self.files.remove(self.files.parody_dir(pid))
        for sid in old_songs:
            report.folders += self.files.remove(self.files.song_dir(sid))
        keep = self.songs.all_ids() | self.parodies.all_ids()
        report.folders += self.files.purge_older_than(self.retention, keep=keep)
        if report.folders or report.songs or report.parodies:
            log.info(
                "cleanup removed %d folders, %d songs, %d parodies", len(report.folders), report.songs, report.parodies
            )
        return report

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="lyrix-cleanup", daemon=True)
        self._thread.start()

    def stop(self, timeout: float | None = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.run_once()
            except Exception:
                log.exception("cleanup failed")
            self._stop.wait(self.interval_seconds)
