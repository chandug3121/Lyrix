"""JobQueue and GpuWorker: one job at a time on the GPU.

The API puts jobs on the ``JobQueue`` and returns at once; the
``GpuWorker`` thread takes them off in order and runs the matching
``Pipeline``. Only one job runs at a time, which keeps the RTX 3060's
12 GB for one Demucs or Seed-VC model run and lets every job share the
models that ``ModelRegistry`` loaded at startup.

The worker tells a ``JobListener`` what happens (started, progress, done,
failed). ``JobBoard`` is an in-memory listener; the SQLite repositories
take that role once they exist.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol

from ..config import Settings
from ..domain.errors import LyrixError
from ..domain.models import JobStatus, StageName
from .pipeline import Job, JobContext, JobKind, Pipeline

log = logging.getLogger(__name__)

GENERIC_FAILURE = LyrixError.user_message


class QueueClosed(Exception):
    pass


class JobQueue:
    """Thread-safe FIFO of jobs. ``position`` is 1 for the next job to run."""

    def __init__(self, max_size: int = 100) -> None:
        self.max_size = max_size
        self._items: deque[Job] = deque()
        self._cond = threading.Condition()
        self._closed = False

    def submit(
        self,
        kind: JobKind,
        id: str,
        params: Mapping[str, Any] | None = None,
        resume_from: StageName | None = None,
    ) -> int:
        """Queue a job and return its position. A job id already waiting is
        not queued twice."""
        with self._cond:
            if self._closed:
                raise QueueClosed("the job queue is shut down")
            for pos, job in enumerate(self._items, start=1):
                if job.id == id:
                    return pos
            if len(self._items) >= self.max_size:
                raise LyrixError(
                    f"queue full ({self.max_size} jobs)", "LyriX is very busy right now. Please try again in a few minutes."
                )
            self._items.append(Job(kind, id, dict(params or {}), resume_from))
            self._cond.notify()
            return len(self._items)

    def position(self, id: str) -> int | None:
        """1-based place in line, or None if the job isn't waiting."""
        with self._cond:
            for pos, job in enumerate(self._items, start=1):
                if job.id == id:
                    return pos
            return None

    def get(self, timeout: float | None = None) -> Job | None:
        """Next job, waiting up to ``timeout`` seconds; None on timeout or close."""
        with self._cond:
            if not self._items and not self._closed:
                self._cond.wait(timeout)
            if not self._items:
                return None
            return self._items.popleft()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def closed(self) -> bool:
        return self._closed

    def __len__(self) -> int:
        with self._cond:
            return len(self._items)


class JobListener(Protocol):
    def on_start(self, job: Job) -> None: ...

    def on_progress(self, job: Job, stage: StageName, progress: float) -> None: ...

    def on_done(self, job: Job, ctx: JobContext) -> None: ...

    def on_failed(self, job: Job, stage: StageName | None, user_message: str) -> None: ...


@dataclass
class JobState:
    status: JobStatus = JobStatus.QUEUED
    stage: StageName | None = None
    progress: float = 0.0
    error: str | None = None
    timings: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


class JobBoard:
    """In-memory ``JobListener``: the latest state of every job it has seen."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: dict[str, JobState] = {}

    def get(self, id: str) -> JobState | None:
        with self._lock:
            return self._states.get(id)

    def _state(self, job: Job) -> JobState:
        return self._states.setdefault(job.id, JobState())

    def on_start(self, job: Job) -> None:
        with self._lock:
            s = self._state(job)
            s.status, s.error = JobStatus.RUNNING, None

    def on_progress(self, job: Job, stage: StageName, progress: float) -> None:
        with self._lock:
            s = self._state(job)
            s.stage, s.progress = stage, progress

    def on_done(self, job: Job, ctx: JobContext) -> None:
        with self._lock:
            s = self._state(job)
            s.status, s.progress = JobStatus.DONE, 100.0
            s.timings, s.meta = dict(ctx.timings), dict(ctx.meta)

    def on_failed(self, job: Job, stage: StageName | None, user_message: str) -> None:
        with self._lock:
            s = self._state(job)
            s.status, s.stage, s.error = JobStatus.FAILED, stage, user_message


ContextFactory = Callable[[Job], JobContext]


def folder_context_factory(settings: Settings) -> ContextFactory:
    """Song jobs work in ``songs/<id>``; parody jobs in ``parodies/<id>``,
    reading the song from ``songs/<params['song_id']>``."""

    def make(job: Job) -> JobContext:
        if job.kind is JobKind.SONG:
            return JobContext(job, settings.songs_dir / job.id, settings)
        song_id = job.params.get("song_id")
        if not song_id:
            raise LyrixError(f"parody job {job.id} has no song_id", "Please prepare the song again.")
        return JobContext(job, settings.parodies_dir / job.id, settings, song_dir=settings.songs_dir / str(song_id))

    return make


class GpuWorker:
    """Background thread that runs one job at a time."""

    def __init__(
        self,
        queue: JobQueue,
        pipelines: Mapping[JobKind, Pipeline],
        context_factory: ContextFactory,
        listener: JobListener | None = None,
        poll_seconds: float = 0.5,
        after_job: Callable[[], None] | None = None,
    ) -> None:
        self.queue = queue
        self.pipelines = dict(pipelines)
        self.context_factory = context_factory
        self.listener: JobListener = listener or JobBoard()
        self.poll_seconds = poll_seconds
        self.after_job = after_job  # e.g. free cached GPU memory between jobs
        self.current: Job | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="lyrix-gpu-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float | None = 10.0) -> None:
        """Stop after the current job (jobs still waiting stay in the queue)."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def run_once(self, timeout: float | None = 0.0) -> Job | None:
        """Take one job off the queue and run it here, in the caller's thread."""
        job = self.queue.get(timeout)
        if job is not None:
            self._run(job)
        return job

    def _loop(self) -> None:
        while not self._stop.is_set():
            job = self.queue.get(self.poll_seconds)
            if job is None:
                if self.queue.closed:
                    return
                continue
            self._run(job)

    def _run(self, job: Job) -> None:
        """Run one job. Never raises: every failure ends as ``on_failed``
        with a message fit for the user; details go to the log."""
        self.current = job
        ctx: JobContext | None = None
        try:
            self.listener.on_start(job)
            pipeline = self.pipelines.get(job.kind)
            if pipeline is None:
                raise LyrixError(f"no pipeline for {job.kind.value} jobs")
            ctx = self.context_factory(job)
            ctx.workdir.mkdir(parents=True, exist_ok=True)
            pipeline.run(
                ctx,
                start_at=job.resume_from,
                on_progress=lambda stage, pct: self.listener.on_progress(job, stage, pct),
            )
            self.listener.on_done(job, ctx)
            log.info("%s %s done in %.1fs %s", job.kind.value, job.id, sum(ctx.timings.values()), ctx.timings)
        except LyrixError as exc:
            log.warning("%s %s failed at %s: %s", job.kind.value, job.id, ctx and ctx.stage, exc)
            self._fail(job, ctx, exc.user_message)
        except Exception:
            log.exception("%s %s crashed at %s", job.kind.value, job.id, ctx and ctx.stage)
            self._fail(job, ctx, GENERIC_FAILURE)
        finally:
            if ctx is not None:
                ctx.forget_clips()
            self.current = None
            if self.after_job is not None:
                try:
                    self.after_job()
                except Exception:
                    log.exception("after_job hook failed")

    def _fail(self, job: Job, ctx: JobContext | None, message: str) -> None:
        try:
            self.listener.on_failed(job, ctx.stage if ctx else None, message)
        except Exception:
            log.exception("could not record failure of %s", job.id)
