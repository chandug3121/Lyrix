"""Convert stage: the guide vocal re-sung in the original singer's voice.

Takes ``guide.wav`` (TTS words on the singer's tune) and the song's
``reference.wav`` (the singer's cleanest 20 to 30 s) and writes
``new_vocals.wav``. Only the sung lines are converted: their spans (from
``guide.json``) are padded, neighbours are joined, and each stretch goes
through the ``VoiceConverter`` on its own. The silence in between is
never sent to the model, which is the main saving that keeps a render
under 3 minutes.

Until the ``Stage`` base class and ``JobContext`` arrive with the pipeline,
the stage is called as ``convert(guide, lines, reference, workdir, report)``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..audio import rms
from ..domain.errors import ConversionError
from ..domain.models import StageName
from ..domain.values import AudioClip, LyricLine
from ..engines.converter import Segment, SegmentConverter, VoiceConverter, sung_segments
from .guide import GUIDE_META_FILE

NEW_VOCALS_FILE = "new_vocals.wav"

Report = Callable[[float], None]
AudioSaver = Callable[[AudioClip, Path], Path]


@dataclass(frozen=True)
class ConvertedVocal:
    clip: AudioClip
    segments: list[Segment]
    path: Path
    engine: str

    @property
    def converted_seconds(self) -> float:
        return sum(s.length for s in self.segments)


def load_guide_lines(workdir: Path) -> list[LyricLine]:
    """The line spans ``GuideStage`` wrote to ``guide.json``."""
    try:
        meta = json.loads((workdir / GUIDE_META_FILE).read_text(encoding="utf-8"))
        return [LyricLine(l["text"], float(l["start"]), float(l["end"])) for l in meta["lines"]]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ConversionError(f"guide.json unreadable in {workdir}: {exc}", "Please render this parody again.") from exc


class ConvertStage:
    name = StageName.CONVERT
    weight = 0.5

    def __init__(
        self,
        converter: VoiceConverter,
        saver: AudioSaver | None = None,
        pad: float = 0.15,
        join_gap: float = 0.6,
        max_segment: float = 30.0,
    ) -> None:
        self.converter = SegmentConverter(converter)
        self.saver = saver or (lambda clip, path: clip.save(path))
        self.pad = pad
        self.join_gap = join_gap
        self.max_segment = max_segment

    def convert(
        self,
        guide: AudioClip,
        lines: list[LyricLine],
        reference: AudioClip,
        workdir: Path,
        report: Report | None = None,
    ) -> ConvertedVocal:
        report = report or (lambda pct: None)
        workdir.mkdir(parents=True, exist_ok=True)
        report(0)
        segments = sung_segments(
            ((l.start, l.end) for l in lines), guide.duration, self.pad, self.join_gap, self.max_segment
        )
        if not segments:
            raise ConversionError("no sung lines inside the guide", "None of your lyric lines fall inside the song.")

        clip = self.converter.convert_segments(guide, reference, segments, lambda pct: report(0.95 * pct))
        if rms(clip.samples) < 1e-5:
            raise ConversionError("converted vocal is silent")
        peak = float(abs(clip.samples).max())
        if peak > 0.99:
            clip = AudioClip(clip.samples * (0.99 / peak), clip.sr)

        path = self.saver(clip, workdir / NEW_VOCALS_FILE)
        report(100)
        return ConvertedVocal(clip, segments, path, self.converter.name)
