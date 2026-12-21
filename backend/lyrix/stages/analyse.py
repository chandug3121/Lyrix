"""Analyse stage: learn what the singer does in ``vocals.wav``.

Three results, written to the song's folder:

* ``phrases.json`` - the sung phrases (start/end of each line), found from
  the loudness envelope. Parody lines are matched to these.
* ``melody.npy`` - the pitch contour every 10 ms (WORLD, via a
  ``PitchTracker``). The guide vocal is retuned to it.
* ``reference.wav`` - 20 to 30 s of the cleanest solo singing, used by
  Seed-VC as the voice sample. Phrases are ranked by how much of them is
  clearly pitched (voiced) and how close their level is to the singer's
  usual level (quiet stretches are usually bleed or backing vocals), then
  the best ones are joined in song order with short fades.

With a ``WordTimer`` (WhisperX on the server) the stage also writes
``words.json``, the time of every sung word, and tightens the phrases to
them (see ``wordtiming``). Word timing is an extra: if it fails the song
is still prepared with the loudness-based phrases.

``phrases.json`` also records the melody frame period and the guide voice
picked from the singer's pitch, so later stages can reload everything
with ``load_analysis``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from ..domain.errors import AnalysisError, LyrixError
from ..domain.models import StageName
from ..domain.values import AudioClip, GuideVoice, Melody, Phrase, Word
from ..engines.pitch import PitchTracker
from ..engines.words import WordTimer
from ..jobs.pipeline import JobContext, Stage
from .separate import VOCALS_FILE
from .wordtiming import WORDS_FILE, save_words, tighten_phrases

log = logging.getLogger(__name__)

PHRASES_FILE = "phrases.json"
MELODY_FILE = "melody.npy"
REFERENCE_FILE = "reference.wav"

Report = Callable[[float], None]
AudioSaver = Callable[[AudioClip, Path], Path]


# -- phrase detection ---------------------------------------------------


def envelope_db(mono: np.ndarray, sr: int, hop: float = 0.02) -> np.ndarray:
    """RMS loudness in dB for each ``hop``-second frame."""
    h = max(1, int(round(sr * hop)))
    n = mono.shape[0] // h
    if n == 0:
        return np.zeros(0)
    frames = mono[: n * h].reshape(n, h).astype(np.float64)
    return 20 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-9)


def find_phrases(
    vocals: AudioClip,
    threshold_db: float = 20.0,
    floor_db: float = -50.0,
    min_silence: float = 0.35,
    min_phrase: float = 0.6,
    hop: float = 0.02,
) -> list[Phrase]:
    """Split the vocal into sung phrases.

    A frame counts as singing when it is within ``threshold_db`` of the
    loud end of the track (95th percentile) and above ``floor_db``. Gaps
    shorter than ``min_silence`` are bridged and blips shorter than
    ``min_phrase`` dropped.
    """
    db = envelope_db(vocals.mono().samples[:, 0], vocals.sr, hop)
    if db.size == 0:
        return []
    active = db > max(float(np.percentile(db, 95)) - threshold_db, floor_db)

    spans: list[list[float]] = []
    i = 0
    while i < active.size:
        if not active[i]:
            i += 1
            continue
        j = i
        while j < active.size and active[j]:
            j += 1
        start, end = i * hop, min(j * hop, vocals.duration)
        if spans and start - spans[-1][1] < min_silence:
            spans[-1][1] = end
        else:
            spans.append([start, end])
        i = j
    return [Phrase(round(s, 3), round(e, 3)) for s, e in spans if e - s >= min_phrase]


# -- reference clip -----------------------------------------------------


@dataclass(frozen=True)
class Reference:
    clip: AudioClip
    segments: list[Phrase]  # where in the song each piece came from


def _phrase_scores(vocals: AudioClip, melody: Melody, phrases: list[Phrase]) -> list[float]:
    levels = []
    for p in phrases:
        seg = vocals.slice(p.start, p.end).samples
        levels.append(20 * np.log10(np.sqrt(np.mean(seg.astype(np.float64) ** 2)) + 1e-9) if seg.size else -120.0)
    typical = float(np.median(levels))
    scores = []
    for p, level in zip(phrases, levels):
        f0 = melody.slice(p.start, p.end)
        voiced = float(np.mean(f0 > 0)) if f0.size else 0.0
        scores.append(voiced - 0.05 * abs(level - typical))
    return scores


def pick_reference(
    vocals: AudioClip,
    melody: Melody,
    phrases: list[Phrase],
    min_seconds: float = 20.0,
    max_seconds: float = 30.0,
    fade: float = 0.02,
) -> Reference:
    """Join the cleanest phrases into a 20 to 30 s mono voice sample.

    Short songs with less than ``min_seconds`` of singing use all of it.
    """
    if not phrases:
        raise AnalysisError("no sung phrases to pick a reference from")
    scores = _phrase_scores(vocals, melody, phrases)
    order = sorted(range(len(phrases)), key=lambda k: (-scores[k], phrases[k].start))
    chosen: list[Phrase] = []
    total = 0.0
    for k in order:
        if total >= min_seconds:
            break
        p = phrases[k]
        take = min(p.length, max_seconds - total)
        if take <= 0:
            break
        chosen.append(Phrase(p.start, p.start + take))
        total += take
    chosen.sort(key=lambda p: p.start)

    mono = vocals.mono()
    n_fade = max(1, int(fade * vocals.sr))
    pieces = []
    for p in chosen:
        seg = mono.slice(p.start, p.end).samples[:, 0].copy()
        n = min(n_fade, seg.size // 2)
        if n:
            ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
            seg[:n] *= ramp
            seg[-n:] *= ramp[::-1]
        pieces.append(seg)
    return Reference(AudioClip(np.concatenate(pieces), vocals.sr), chosen)


# -- stage --------------------------------------------------------------


@dataclass(frozen=True)
class AnalysedSong:
    phrases: list[Phrase]
    melody: Melody
    reference: Reference
    guide_voice: GuideVoice
    phrases_path: Path
    melody_path: Path
    reference_path: Path
    words: list[Word] = field(default_factory=list)
    words_path: Path | None = None

    @property
    def phrase_count(self) -> int:
        return len(self.phrases)


@dataclass(frozen=True)
class SavedAnalysis:
    """What ``load_analysis`` reads back for the parody stages."""

    phrases: list[Phrase]
    melody: Melody
    guide_voice: GuideVoice
    reference_path: Path


class AnalyseStage(Stage):
    name = StageName.ANALYSE
    weight = 0.4

    def __init__(
        self,
        tracker: PitchTracker,
        saver: AudioSaver | None = None,
        min_sung_seconds: float = 3.0,
        word_timer: WordTimer | None = None,
    ) -> None:
        self.tracker = tracker
        self.word_timer = word_timer
        self.saver = saver or (lambda clip, path: clip.save(path))
        self.min_sung_seconds = min_sung_seconds

    def run(self, ctx: JobContext) -> AnalysedSong:
        result = self.analyse(ctx.clip(ctx.workdir / VOCALS_FILE), ctx.workdir, ctx.reporter(self.name))
        ctx.keep(result.reference_path, result.reference.clip)
        ctx.meta.update(
            phrase_count=result.phrase_count,
            phrases=[{"index": i, "start": p.start, "end": p.end} for i, p in enumerate(result.phrases)],
            guide_voice=result.guide_voice.value,
            word_count=len(result.words),
        )
        return result

    def analyse(self, vocals: AudioClip, workdir: Path, report: Report | None = None) -> AnalysedSong:
        report = report or (lambda pct: None)
        workdir.mkdir(parents=True, exist_ok=True)
        report(0)
        phrases = find_phrases(vocals)
        sung = sum(p.length for p in phrases)
        if sung < self.min_sung_seconds:
            raise AnalysisError(f"only {sung:.1f}s of singing found")
        report(20)

        melody = self.tracker.track(vocals)
        if melody.median_pitch() is None:
            raise AnalysisError("no pitched frames in the vocal", "We couldn't follow the tune of this song.")
        report(55)

        words = self._time_words(vocals)
        if words:
            phrases = tighten_phrases(phrases, words)
        report(75)

        reference = pick_reference(vocals, melody, phrases)
        voice = GuideVoice.from_melody(melody)
        report(90)

        phrases_path = workdir / PHRASES_FILE
        phrases_path.write_text(
            json.dumps(
                {
                    "phrases": [{"start": p.start, "end": p.end} for p in phrases],
                    "melody_frame_period": melody.frame_period,
                    "guide_voice": voice.value,
                    "reference_segments": [{"start": p.start, "end": p.end} for p in reference.segments],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        melody_path = workdir / MELODY_FILE
        np.save(melody_path, np.asarray(melody.f0, dtype=np.float32))
        words_path = save_words(workdir, words) if words else None
        if words_path is None:
            (workdir / WORDS_FILE).unlink(missing_ok=True)  # a re-prepare without words drops stale ones
        reference_path = self.saver(reference.clip, workdir / REFERENCE_FILE)
        report(100)
        return AnalysedSong(
            phrases, melody, reference, voice, phrases_path, melody_path, reference_path, words, words_path
        )

    def _time_words(self, vocals: AudioClip) -> list[Word]:
        """Word timings, or none when there is no timer or it fails."""
        if self.word_timer is None:
            return []
        try:
            return self.word_timer.time_words(vocals)
        except LyrixError as exc:
            log.warning("word timing skipped: %s", exc)
        except Exception:  # never lose a song to the optional step
            log.exception("word timing crashed; using loudness phrases only")
        return []


def load_analysis(workdir: Path) -> SavedAnalysis:
    """Read what ``AnalyseStage`` wrote, for the parody stages."""
    try:
        meta = json.loads((workdir / PHRASES_FILE).read_text(encoding="utf-8"))
        f0 = np.load(workdir / MELODY_FILE).astype(np.float64)
        phrases = [Phrase(p["start"], p["end"]) for p in meta["phrases"]]
        melody = Melody(f0, float(meta["melody_frame_period"]))
        voice = GuideVoice(meta["guide_voice"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise AnalysisError(f"analysis files unreadable in {workdir}: {exc}", "This song needs preparing again.") from exc
    return SavedAnalysis(phrases, melody, voice, workdir / REFERENCE_FILE)
