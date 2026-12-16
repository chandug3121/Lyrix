"""Pipeline, JobContext and the Stage base class.

A job (preparing one song, or rendering one parody) runs as a
``Pipeline`` of ``Stage`` objects. The worker makes one ``JobContext`` per
job and the pipeline passes it through every stage in order:

* ``ctx.workdir`` is the job's folder. Every stage reads what earlier
  stages wrote there and writes its own files, so a failed job can be
  run again from the stage that failed (``Pipeline.run(ctx, start_at=...)``).
* ``ctx.song_dir`` is the prepared song's folder. For a song job it is the
  workdir itself; a parody job reads the song's stems and analysis there.
* ``ctx.report(stage, pct)`` records a stage's progress (0 to 100). The
  pipeline turns it into overall job progress using each stage's ``weight``.
* ``ctx.clip(path)`` loads audio once per job. A stage that has just made
  a clip hands it over with ``ctx.keep(path, clip)``, so the next stage
  doesn't decode the WAV it just wrote.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, ClassVar, Mapping, Sequence

from ..config import Settings
from ..domain.models import StageName
from ..domain.values import AudioClip

Report = Callable[[float], None]
AudioLoader = Callable[[Path], AudioClip]
ProgressListener = Callable[[StageName, float], None]


class JobKind(str, Enum):
    SONG = "song"  # fetch, separate, analyse
    PARODY = "parody"  # align, guide, convert, mix


@dataclass(frozen=True)
class Job:
    """One unit of work for the GPU worker.

    ``params`` carries what the stages need that isn't in a file yet: the
    song source for a song job; lyrics, pitch shift, vocal gain, title and
    the song id for a parody job. ``resume_from`` restarts a failed job at
    that stage.
    """

    kind: JobKind
    id: str
    params: Mapping[str, Any] = field(default_factory=dict)
    resume_from: StageName | None = None


def _default_loader(path: Path) -> AudioClip:
    return AudioClip.load(path)


class JobContext:
    """Shared state for one job, passed through every stage."""

    def __init__(
        self,
        job: Job,
        workdir: Path,
        settings: Settings,
        song_dir: Path | None = None,
        loader: AudioLoader | None = None,
    ) -> None:
        self.job = job
        self.workdir = Path(workdir)
        self.settings = settings
        self.song_dir = Path(song_dir) if song_dir is not None else self.workdir
        self.loader = loader or _default_loader
        self.results: dict[StageName, Any] = {}  # each stage's return value
        self.meta: dict[str, Any] = {}  # facts for the job record: title, duration, phrase_count, output...
        self.timings: dict[str, float] = {}  # seconds per stage
        self.stage: StageName | None = None  # the stage running now (or that failed)
        self.progress: float = 0.0  # overall, 0 to 100
        self._clips: dict[Path, AudioClip] = {}
        self._listener: ProgressListener | None = None

    def param(self, name: str, default: Any = None) -> Any:
        return self.job.params.get(name, default)

    def report(self, stage: StageName, pct: float) -> None:
        pct = min(100.0, max(0.0, float(pct)))
        if self._listener is not None:
            self._listener(stage, pct)

    def reporter(self, stage: StageName) -> Report:
        """A one-argument ``report(pct)`` for the stage helpers that take one."""
        return lambda pct: self.report(stage, pct)

    def clip(self, path: Path) -> AudioClip:
        key = Path(path).resolve()
        if key not in self._clips:
            self._clips[key] = self.loader(Path(path))
        return self._clips[key]

    def keep(self, path: Path, clip: AudioClip) -> None:
        self._clips[Path(path).resolve()] = clip

    def forget_clips(self) -> None:
        self._clips.clear()


class Stage(ABC):
    """Base for every pipeline step: a ``name``, a relative ``weight`` (its
    share of the job's run time, for the progress bar) and ``run(ctx)``."""

    name: ClassVar[StageName]
    weight: ClassVar[float] = 1.0

    @abstractmethod
    def run(self, ctx: JobContext) -> Any:
        """Do the work, reading and writing files in the job folders."""


@dataclass(frozen=True)
class PipelineResult:
    timings: dict[str, float]
    results: dict[StageName, Any]

    @property
    def total_seconds(self) -> float:
        return sum(self.timings.values())


class Pipeline:
    """Runs stages in order, times them and reports overall progress."""

    def __init__(self, name: str, stages: Sequence[Stage], clock: Callable[[], float] = time.perf_counter) -> None:
        if not stages:
            raise ValueError("a pipeline needs at least one stage")
        names = [s.name for s in stages]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate stages in {name}: {names}")
        if any(s.weight <= 0 for s in stages):
            raise ValueError("stage weights must be positive")
        self.name = name
        self.stages = list(stages)
        self.clock = clock

    @property
    def stage_names(self) -> list[StageName]:
        return [s.name for s in self.stages]

    def run(
        self,
        ctx: JobContext,
        start_at: StageName | None = None,
        on_progress: ProgressListener | None = None,
    ) -> PipelineResult:
        """Run the stages (from ``start_at`` when resuming a failed job).

        ``on_progress(stage, overall_pct)`` is called whenever a stage
        reports. On failure the exception propagates unchanged, with
        ``ctx.stage`` left at the stage that failed.
        """
        first = 0
        if start_at is not None:
            if start_at not in self.stage_names:
                raise ValueError(f"{self.name} pipeline has no stage {start_at.value}")
            first = self.stage_names.index(start_at)

        total = sum(s.weight for s in self.stages)
        done = sum(s.weight for s in self.stages[:first])
        notify = on_progress or (lambda stage, pct: None)

        def listener(stage: StageName, pct: float) -> None:
            weight = next((s.weight for s in self.stages if s.name == stage), 0.0)
            overall = 100.0 * (done + weight * pct / 100.0) / total
            ctx.progress = max(ctx.progress, round(overall, 1))  # never goes backwards
            notify(stage, ctx.progress)

        ctx._listener = listener
        try:
            for stage in self.stages[first:]:
                ctx.stage = stage.name
                ctx.report(stage.name, 0)
                started = self.clock()
                ctx.results[stage.name] = stage.run(ctx)
                ctx.timings[stage.name.value] = round(self.clock() - started, 3)
                ctx.report(stage.name, 100)
                done += stage.weight
        finally:
            ctx._listener = None
        return PipelineResult(dict(ctx.timings), dict(ctx.results))
