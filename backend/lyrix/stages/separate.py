"""Separate stage: split ``song.wav`` into ``vocals.wav`` and ``instrumental.wav``.

In a pipeline, ``run(ctx)`` reads ``song.wav`` from the job folder;
``separate(song, workdir, report)`` does the work.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..domain.errors import SeparationError
from ..domain.models import StageName
from ..domain.values import AudioClip
from ..engines.separator import Separator
from ..audio import rms
from ..jobs.pipeline import JobContext, Stage
from .fetch import SONG_FILE

VOCALS_FILE = "vocals.wav"
INSTRUMENTAL_FILE = "instrumental.wav"

Report = Callable[[float], None]
AudioSaver = Callable[[AudioClip, Path], Path]


@dataclass(frozen=True)
class SeparatedSong:
    vocals: AudioClip
    instrumental: AudioClip
    vocals_path: Path
    instrumental_path: Path
    engine: str


class SeparateStage(Stage):
    name = StageName.SEPARATE
    weight = 0.5

    def __init__(self, separator: Separator, saver: AudioSaver | None = None) -> None:
        self.separator = separator
        self.saver = saver or (lambda clip, path: clip.save(path))

    def run(self, ctx: JobContext) -> SeparatedSong:
        result = self.separate(ctx.clip(ctx.workdir / SONG_FILE), ctx.workdir, ctx.reporter(self.name))
        ctx.keep(result.vocals_path, result.vocals)
        ctx.keep(result.instrumental_path, result.instrumental)
        ctx.meta["separator"] = result.engine
        return result

    def separate(self, song: AudioClip, workdir: Path, report: Report | None = None) -> SeparatedSong:
        report = report or (lambda pct: None)
        workdir.mkdir(parents=True, exist_ok=True)
        report(0)
        vocals, inst = self.separator.separate(song)
        if vocals.frames != song.frames or inst.frames != song.frames:
            raise SeparationError(f"separator returned {vocals.frames}/{inst.frames} frames for {song.frames}")
        if rms(vocals.samples) < 1e-4:
            raise SeparationError("vocal stem is silent", "We couldn't find a singer's voice in this song.")
        report(80)
        vocals_path = self.saver(vocals, workdir / VOCALS_FILE)
        inst_path = self.saver(inst, workdir / INSTRUMENTAL_FILE)
        report(100)
        return SeparatedSong(vocals, inst, vocals_path, inst_path, self.separator.name)
