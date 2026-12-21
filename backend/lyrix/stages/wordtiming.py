"""Use the singer's word timings to place parody lines more tightly.

Word timings (from a ``WordTimer``, saved as ``words.json`` next to the
song's other analysis files) are optional: when they are missing every
function here leaves the loudness-based phrases as they were.

* ``tighten_phrases`` trims each phrase to its first and last sung word
  (reverb tails and breaths no longer count as singing) and splits a
  phrase where the singer pauses between words long enough for a breath,
  which the loudness envelope often bridges because of reverb or bleed.
* ``word_breaks`` lists the pauses between words. ``LyricAligner`` splits
  a phrase at one of them, instead of at its exact middle, when it needs
  more spans than there are phrases, so no word is cut in half.
* ``snap_to_word`` moves a hand-typed ``[mm:ss]`` timestamp onto the
  nearest word onset when one is close.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ..domain.values import Phrase, Word

log = logging.getLogger(__name__)

WORDS_FILE = "words.json"


@dataclass(frozen=True)
class Break:
    """A pause between two sung words: ``time`` is its middle."""

    time: float
    gap: float


def save_words(workdir: Path, words: Sequence[Word]) -> Path:
    path = workdir / WORDS_FILE
    rows = [{"text": w.text, "start": w.start, "end": w.end, "score": w.score} for w in words]
    path.write_text(json.dumps({"words": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_words(workdir: Path) -> list[Word]:
    """The words saved for a song; empty when it was prepared without them."""
    path = workdir / WORDS_FILE
    if not path.exists():
        return []
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
        return [Word(w["text"], float(w["start"]), float(w["end"]), w.get("score")) for w in meta["words"]]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        # Word timing only sharpens the alignment; carry on without it.
        log.warning("ignoring unreadable %s: %s", path, exc)
        return []


def _words_in(phrase: Phrase, words: Sequence[Word]) -> list[Word]:
    return [w for w in words if phrase.start <= w.middle < phrase.end]


def tighten_phrases(
    phrases: Sequence[Phrase],
    words: Sequence[Word],
    pad: float = 0.05,
    split_gap: float = 0.35,
    min_phrase: float = 0.6,
) -> list[Phrase]:
    """Trim phrases to their words and split them at long pauses.

    A phrase with no words in it (Whisper missed it, or it is humming) is
    kept unchanged. A split only happens when both sides keep at least
    ``min_phrase`` seconds, so the result never has slivers.
    """
    out: list[Phrase] = []
    for phrase in sorted(phrases, key=lambda p: p.start):
        inside = sorted(_words_in(phrase, words), key=lambda w: w.start)
        if not inside:
            out.append(phrase)
            continue
        groups: list[list[Word]] = [[inside[0]]]
        for w in inside[1:]:
            if w.start - groups[-1][-1].end < split_gap:
                groups[-1].append(w)
            else:
                groups.append([w])
        spans = [
            Phrase(max(phrase.start, g[0].start - pad), min(phrase.end, max(g[-1].end, g[0].start) + pad)) for g in groups
        ]
        merged: list[Phrase] = [spans[0]]
        for span in spans[1:]:
            if span.length < min_phrase or merged[-1].length < min_phrase:
                merged[-1] = Phrase(merged[-1].start, span.end)
            else:
                merged.append(span)
        for span in merged:
            out.append(span if span.length >= min_phrase else _widen(span, phrase, min_phrase))
    return [Phrase(round(p.start, 3), round(p.end, 3)) for p in out]


def _widen(span: Phrase, within: Phrase, length: float) -> Phrase:
    """Grow a too-short span to ``length`` around its middle, inside ``within``."""
    if within.length <= length:
        return within
    mid = (span.start + span.end) / 2
    start = min(max(within.start, mid - length / 2), within.end - length)
    return Phrase(start, start + length)


def word_breaks(words: Sequence[Word]) -> list[Break]:
    """Every point between two consecutive words, with the pause length."""
    ordered = sorted(words, key=lambda w: w.start)
    return [
        Break(round((a.end + b.start) / 2, 3), round(max(0.0, b.start - a.end), 3)) for a, b in zip(ordered, ordered[1:])
    ]


def best_break(phrase: Phrase, breaks: Sequence[Break], middle_share: float = 0.5) -> float | None:
    """Where to split ``phrase`` in two, or None to split at its middle.

    Only breaks in the middle ``middle_share`` of the phrase count, so
    both halves stay a usable length; among those the longest pause wins,
    then the one closest to the middle.
    """
    mid = (phrase.start + phrase.end) / 2
    half = phrase.length * middle_share / 2
    near = [b for b in breaks if mid - half <= b.time <= mid + half]
    if not near:
        return None
    return max(near, key=lambda b: (b.gap, -abs(b.time - mid))).time


def snap_to_word(t: float, words: Sequence[Word], reach: float = 0.3) -> float:
    """The start of the word nearest ``t`` if it is within ``reach`` seconds."""
    if not words:
        return t
    nearest = min(words, key=lambda w: abs(w.start - t))
    return nearest.start if abs(nearest.start - t) <= reach else t
