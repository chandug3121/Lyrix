"""Guide stage: the parody lyrics sung on the original tune by a TTS voice.

For every aligned ``LyricLine``:

1. the ``TtsEngine`` says the line in Telugu (male or female voice,
   picked automatically from the singer's pitch with
   ``GuideVoice.from_melody``);
2. the ``WorldRetuner`` stretches it to the line's time span and sings it
   on the singer's melody for that span;
3. it is faded in and out and placed on a song-length timeline.

Repeated lines (a chorus) are only sent to the TTS engine once.

Writes ``guide.wav`` (mono, 44.1 kHz) and ``guide.json`` (the voice and
the line spans, which the convert stage uses to convert only the sung
parts). The guide is never played to the user.

In a pipeline, ``run(ctx)`` reads ``lines.json`` (align stage) and the
song's analysis, and takes the job's ``pitch_shift`` param in semitones;
``guide(lines, melody, song_length, workdir, report)`` does the work.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from ..audio import SAMPLE_RATE, resample
from ..domain.errors import TtsError
from ..domain.models import StageName
from ..domain.values import AudioClip, GuideVoice, LyricLine, Melody
from ..engines.retune import WorldRetuner
from ..engines.tts import TtsEngine
from ..jobs.pipeline import JobContext, Stage
from .align import load_lines
from .analyse import load_analysis
from .separate import INSTRUMENTAL_FILE

GUIDE_FILE = "guide.wav"
GUIDE_META_FILE = "guide.json"

Report = Callable[[float], None]
AudioSaver = Callable[[AudioClip, Path], Path]


@dataclass(frozen=True)
class GuideVocal:
    clip: AudioClip
    voice: GuideVoice
    lines: list[LyricLine]
    path: Path
    meta_path: Path


def _fade(x: np.ndarray, n: int) -> np.ndarray:
    n = min(n, x.size // 4)
    if n > 0:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    return x


class GuideStage(Stage):
    name = StageName.GUIDE
    weight = 0.2

    def __init__(
        self,
        tts: TtsEngine,
        retuner: WorldRetuner | None = None,
        saver: AudioSaver | None = None,
        out_sr: int = SAMPLE_RATE,
        fade: float = 0.01,
        semitones: float = 0.0,
    ) -> None:
        self.tts = tts
        self.retuner = retuner or WorldRetuner()
        self.saver = saver or (lambda clip, path: clip.save(path))
        self.out_sr = out_sr
        self.fade = fade
        self.semitones = semitones

    def run(self, ctx: JobContext) -> GuideVocal:
        lines = load_lines(ctx.workdir)
        analysis = load_analysis(ctx.song_dir)
        song_length = ctx.clip(ctx.song_dir / INSTRUMENTAL_FILE).duration
        semitones = float(ctx.param("pitch_shift", self.semitones) or 0.0)
        result = self.guide(
            lines, analysis.melody, song_length, ctx.workdir, ctx.reporter(self.name), semitones=semitones
        )
        ctx.keep(result.path, result.clip)
        ctx.meta["guide_voice"] = result.voice.value
        return result

    def guide(
        self,
        lines: list[LyricLine],
        melody: Melody,
        song_length: float,
        workdir: Path,
        report: Report | None = None,
        semitones: float | None = None,
    ) -> GuideVocal:
        report = report or (lambda pct: None)
        semitones = self.semitones if semitones is None else semitones
        if not lines:
            raise TtsError("no lyric lines", "Please enter at least one lyric line.")
        if song_length <= 0:
            raise TtsError("song_length must be positive")
        workdir.mkdir(parents=True, exist_ok=True)
        report(0)

        voice = GuideVoice.from_melody(melody)
        sr = self.retuner.sr
        timeline = np.zeros(int(round(song_length * sr)), dtype=np.float32)
        spoken: dict[str, AudioClip] = {}
        fade_n = int(self.fade * sr)

        for k, line in enumerate(lines):
            start, end = max(0.0, line.start), min(line.end, song_length)
            if end > start:
                speech = spoken.get(line.text)
                if speech is None:
                    speech = spoken[line.text] = self.tts.speak(line.text, voice)
                target = melody.slice(start, end)
                sung = self.retuner.sing(speech, target, melody.frame_period, semitones)
                a = int(round(start * sr))
                b = min(timeline.size, a + sung.frames)
                if b > a:
                    timeline[a:b] += _fade(sung.samples[: b - a, 0].copy(), fade_n)
            report(95 * (k + 1) / len(lines))

        peak = float(np.max(np.abs(timeline))) if timeline.size else 0.0
        if peak > 0.95:  # overlapping lines can add up
            timeline *= 0.95 / peak
        clip = AudioClip(resample(timeline, sr, self.out_sr), self.out_sr)

        path = self.saver(clip, workdir / GUIDE_FILE)
        meta_path = workdir / GUIDE_META_FILE
        meta_path.write_text(
            json.dumps(
                {
                    "voice": voice.value,
                    "tts_engine": self.tts.name,
                    "lines": [{"text": l.text, "start": l.start, "end": l.end} for l in lines],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        report(100)
        return GuideVocal(clip, voice, list(lines), path, meta_path)
