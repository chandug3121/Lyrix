"""Match parody lyric lines to the singer's phrases.

Rules, in priority order:

1. A line that starts with a timestamp, e.g. ``[01:12.5] new words``,
   starts exactly there and runs to the end of the phrase it falls in
   (or until the next line starts).
2. Lines without a timestamp are given the singer's phrases in order.
   When there are more phrases than lines, the neighbouring phrases with
   the smallest gap are merged; when there are fewer, the longest
   phrases are split in half. This keeps each line on real sung audio.
3. If a run of untimed lines has no phrases to use, its time window is
   split evenly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..domain.errors import AlignmentError
from ..domain.values import LyricLine, Phrase

_TIMESTAMP = re.compile(r"^\s*\[(\d{1,2}):(\d{1,2}(?:\.\d+)?)\]\s*(.*)$")


@dataclass(frozen=True)
class ParsedLine:
    text: str
    timestamp: float | None


def parse_lyrics(raw: str) -> list[ParsedLine]:
    """Split raw lyrics into lines, reading optional ``[mm:ss.xx]`` stamps."""
    lines: list[ParsedLine] = []
    for row in raw.splitlines():
        row = row.strip()
        if not row:
            continue
        m = _TIMESTAMP.match(row)
        if m:
            minutes, seconds, text = int(m.group(1)), float(m.group(2)), m.group(3).strip()
            if seconds >= 60:
                raise AlignmentError(f"bad timestamp in '{row}'", "Timestamps must look like [mm:ss], with seconds under 60.")
            if text:
                lines.append(ParsedLine(text, minutes * 60 + seconds))
        else:
            lines.append(ParsedLine(row, None))
    return lines


def fit_phrases(count: int, phrases: list[Phrase]) -> list[Phrase]:
    """Merge or split ``phrases`` until there are exactly ``count`` of them."""
    if count <= 0 or not phrases:
        return []
    spans = sorted(phrases, key=lambda p: p.start)
    while len(spans) > count:
        gaps = [spans[k + 1].start - spans[k].end for k in range(len(spans) - 1)]
        k = gaps.index(min(gaps))
        spans[k : k + 2] = [Phrase(spans[k].start, spans[k + 1].end)]
    while len(spans) < count:
        k = max(range(len(spans)), key=lambda q: spans[q].length)
        p = spans[k]
        mid = (p.start + p.end) / 2
        spans[k : k + 1] = [Phrase(p.start, mid), Phrase(mid, p.end)]
    return spans


def _even_split(count: int, lo: float, hi: float) -> list[Phrase]:
    step = (hi - lo) / count
    return [Phrase(lo + i * step, lo + (i + 1) * step) for i in range(count)]


class LyricAligner:
    """Turns raw lyrics plus detected phrases into timed ``LyricLine``s."""

    def __init__(self, gap: float = 0.15, min_line: float = 0.4, default_anchor_length: float = 3.0) -> None:
        self.gap = gap
        self.min_line = min_line
        self.default_anchor_length = default_anchor_length

    def align(self, raw_lyrics: str, phrases: list[Phrase], song_length: float) -> list[LyricLine]:
        if song_length <= 0:
            raise AlignmentError("song_length must be positive")
        parsed = parse_lyrics(raw_lyrics)
        if not parsed:
            raise AlignmentError("no lyrics", "Please enter at least one lyric line.")
        for line in parsed:
            if line.timestamp is not None and line.timestamp >= song_length:
                raise AlignmentError(
                    f"timestamp {line.timestamp} beyond song end {song_length}",
                    "A timestamp is later than the end of the song.",
                )

        phrases = sorted((p for p in phrases if p.start < song_length), key=lambda p: p.start)
        spans: list[Phrase | None] = [None] * len(parsed)

        # 1. Timestamped lines.
        anchors = [i for i, line in enumerate(parsed) if line.timestamp is not None]
        for i in anchors:
            start = parsed[i].timestamp  # type: ignore[assignment]
            home = next((p for p in phrases if p.start <= start < p.end), None)
            end = home.end if home else start + self.default_anchor_length
            spans[i] = Phrase(start, min(end, song_length))

        # 2./3. Runs of untimed lines between anchors.
        i = 0
        while i < len(parsed):
            if spans[i] is not None:
                i += 1
                continue
            j = i
            while j < len(parsed) and spans[j] is None:
                j += 1
            lo = spans[i - 1].end if i > 0 else 0.0  # type: ignore[union-attr]
            hi = spans[j].start if j < len(parsed) else song_length  # type: ignore[union-attr]
            if hi - lo < self.min_line * (j - i):
                raise AlignmentError(
                    f"no room for lines {i}-{j - 1} between {lo:.2f}s and {hi:.2f}s",
                    "Some timestamps are too close together for the lines between them.",
                )
            window = [
                Phrase(max(p.start, lo), min(p.end, hi))
                for p in phrases
                if p.end > lo and p.start < hi and min(p.end, hi) - max(p.start, lo) >= self.min_line
            ]
            chosen = fit_phrases(j - i, window) if window else _even_split(j - i, lo, hi)
            spans[i:j] = chosen
            i = j

        return self._finalise(parsed, spans)  # type: ignore[arg-type]

    def _finalise(self, parsed: list[ParsedLine], spans: list[Phrase]) -> list[LyricLine]:
        order = sorted(range(len(parsed)), key=lambda k: spans[k].start)
        out: list[LyricLine] = []
        for pos, k in enumerate(order):
            start, end = spans[k].start, spans[k].end
            if pos + 1 < len(order):
                end = min(end, spans[order[pos + 1]].start - self.gap)
            end = max(end, start + self.min_line)
            out.append(LyricLine(parsed[k].text, round(start, 3), round(end, 3)))
        return out
