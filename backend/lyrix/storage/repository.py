"""SQLite access: ``Database``, ``SongRepository``, ``ParodyRepository``.

Every repository method opens its own short session, so the API threads
and the GPU worker thread can use the same repositories safely. Records
are returned detached (plain objects that stay readable after the
session closes).

``RepositoryListener`` plugs the repositories into the GPU worker: it is
the ``JobListener`` that writes each job's status, stage and progress to
its row, so state survives a restart and the API reads it from one place.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Generic, Iterator, Sequence, TypeVar

from sqlalchemy import event
from sqlmodel import Session, SQLModel, create_engine, select

from ..domain.models import JobStatus, Parody, Song, SourceKind, StageName, utcnow
from ..jobs.pipeline import Job, JobContext, JobKind

log = logging.getLogger(__name__)

RESTART_MESSAGE = "LyriX restarted while this was waiting. Please try again."

R = TypeVar("R", Song, Parody)


class Database:
    """The SQLAlchemy engine plus a session helper."""

    def __init__(self, url: str) -> None:
        if url.startswith("sqlite:///"):
            path = url.removeprefix("sqlite:///")
            if path and path != ":memory:":
                Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(url, connect_args={"check_same_thread": False} if url.startswith("sqlite") else {})
        if url.startswith("sqlite"):
            event.listen(self.engine, "connect", _sqlite_pragmas)

    def create_tables(self) -> None:
        SQLModel.metadata.create_all(self.engine)

    @contextmanager
    def session(self) -> Iterator[Session]:
        with Session(self.engine, expire_on_commit=False) as session:
            yield session

    def dispose(self) -> None:
        self.engine.dispose()


def _sqlite_pragmas(dbapi_conn: Any, _record: Any) -> None:
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA foreign_keys=ON")
    cur.execute("PRAGMA journal_mode=WAL")  # the API reads while the worker writes
    cur.close()


class _JobRepository(Generic[R]):
    model: type[R]

    def __init__(self, db: Database, min_progress_step: float = 1.0) -> None:
        self.db = db
        self.min_progress_step = min_progress_step  # skip tiny progress writes

    def get(self, id: str) -> R | None:
        with self.db.session() as s:
            return s.get(self.model, id)

    def _change(self, id: str, **fields: Any) -> R | None:
        with self.db.session() as s:
            row = s.get(self.model, id)
            if row is None:
                log.warning("%s %s not found", self.model.__name__, id)
                return None
            for k, v in fields.items():
                setattr(row, k, v)
            s.add(row)
            s.commit()
            return row

    def mark_running(self, id: str) -> R | None:
        return self._change(id, status=JobStatus.RUNNING, started_at=utcnow(), finished_at=None, error=None)

    def update_progress(self, id: str, stage: StageName, progress: float) -> R | None:
        with self.db.session() as s:
            row = s.get(self.model, id)
            if row is None:
                return None
            progress = round(min(100.0, max(0.0, float(progress))), 1)
            if row.stage == stage and abs(progress - row.progress) < self.min_progress_step and progress < 100:
                return row
            row.stage, row.progress = stage, progress
            s.add(row)
            s.commit()
            return row

    def mark_failed(self, id: str, stage: StageName | None, user_message: str) -> R | None:
        fields: dict[str, Any] = dict(status=JobStatus.FAILED, error=user_message, finished_at=utcnow())
        if stage is not None:
            fields["stage"] = stage
        return self._change(id, **fields)

    def unfinished(self) -> list[R]:
        with self.db.session() as s:
            q = select(self.model).where(self.model.status.in_([JobStatus.QUEUED, JobStatus.RUNNING]))
            return list(s.exec(q).all())

    def fail_unfinished(self, message: str = RESTART_MESSAGE) -> int:
        """At startup: jobs left queued or running by a previous process will
        never run (the queue lives in memory), so mark them failed."""
        rows = self.unfinished()
        for row in rows:
            self.mark_failed(row.id, row.stage, message)
        return len(rows)

    def finished_before(self, cutoff: datetime) -> list[R]:
        with self.db.session() as s:
            q = select(self.model).where(
                self.model.status.in_([JobStatus.DONE, JobStatus.FAILED]), self.model.created_at < cutoff
            )
            return list(s.exec(q).all())

    def all_ids(self) -> set[str]:
        with self.db.session() as s:
            return set(s.exec(select(self.model.id)).all())

    def delete(self, ids: Sequence[str]) -> int:
        if not ids:
            return 0
        with self.db.session() as s:
            rows = s.exec(select(self.model).where(self.model.id.in_(list(ids)))).all()
            for row in rows:
                s.delete(row)
            s.commit()
            return len(rows)


class SongRepository(_JobRepository[Song]):
    model = Song

    def create(self, source_kind: SourceKind, source_ref: str, title: str | None = None) -> Song:
        song = Song(source_kind=source_kind, source_ref=source_ref[:500], title=title)
        with self.db.session() as s:
            s.add(song)
            s.commit()
            return song

    def mark_done(self, id: str, title: str | None, duration_s: float | None, phrase_count: int | None) -> Song | None:
        fields: dict[str, Any] = dict(status=JobStatus.DONE, progress=100.0, finished_at=utcnow(), error=None)
        if title:
            fields["title"] = title[:300]
        if duration_s is not None:
            fields["duration_s"] = float(duration_s)
        if phrase_count is not None:
            fields["phrase_count"] = int(phrase_count)
        return self._change(id, **fields)


class ParodyRepository(_JobRepository[Parody]):
    model = Parody

    def create(self, song_id: str, lyrics: str, pitch_shift: float = 0.0, vocal_gain_db: float = 0.0) -> Parody:
        parody = Parody(song_id=song_id, lyrics=lyrics, pitch_shift=pitch_shift, vocal_gain_db=vocal_gain_db)
        with self.db.session() as s:
            s.add(parody)
            s.commit()
            return parody

    def mark_done(self, id: str, timings: dict[str, float]) -> Parody | None:
        return self._change(
            id, status=JobStatus.DONE, progress=100.0, finished_at=utcnow(), error=None, timings=dict(timings)
        )

    def for_song(self, song_id: str) -> list[Parody]:
        with self.db.session() as s:
            q = select(Parody).where(Parody.song_id == song_id).order_by(Parody.created_at)
            return list(s.exec(q).all())

    def done_timings(self, limit: int = 20) -> list[dict[str, float]]:
        """Stage timings of the most recent finished parodies, for ETAs."""
        with self.db.session() as s:
            q = (
                select(Parody)
                .where(Parody.status == JobStatus.DONE)
                .order_by(Parody.finished_at.desc())  # type: ignore[union-attr]
                .limit(limit)
            )
            return [dict(p.timings or {}) for p in s.exec(q).all()]


class RepositoryListener:
    """``JobListener`` that records every job event in SQLite."""

    def __init__(self, songs: SongRepository, parodies: ParodyRepository) -> None:
        self.songs = songs
        self.parodies = parodies

    def _repo(self, job: Job) -> _JobRepository:
        return self.songs if job.kind is JobKind.SONG else self.parodies

    def on_start(self, job: Job) -> None:
        self._repo(job).mark_running(job.id)

    def on_progress(self, job: Job, stage: StageName, progress: float) -> None:
        self._repo(job).update_progress(job.id, stage, progress)

    def on_done(self, job: Job, ctx: JobContext) -> None:
        if job.kind is JobKind.SONG:
            self.songs.mark_done(job.id, ctx.meta.get("title"), ctx.meta.get("duration"), ctx.meta.get("phrase_count"))
        else:
            self.parodies.mark_done(job.id, ctx.timings)

    def on_failed(self, job: Job, stage: StageName | None, user_message: str) -> None:
        self._repo(job).mark_failed(job.id, stage, user_message)
