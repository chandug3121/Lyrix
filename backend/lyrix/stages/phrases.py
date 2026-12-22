"""The user's changes to a prepared song's phrase boundaries.

``AnalyseStage`` finds the phrases; the phrase editor lets the user drag
where one starts or ends. An edit replaces ``phrases`` in the song's
``phrases.json``, so ``AlignStage`` picks it up with no extra step, and
keeps the originals under ``detected`` so they can be brought back.

Only the boundaries move: the number of phrases stays the same, they stay
in order and never overlap, and each keeps at least ``MIN_PHRASE_SECONDS``.
That minimum is above ``LyricAligner.min_line`` (0.4 s), because the
aligner skips anything shorter and every later line would shift by one.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ..domain.errors import PhraseEditError
from ..domain.values import Phrase
from .analyse import PHRASES_FILE

MIN_PHRASE_SECONDS = 0.5
_EPS = 1e-6

_write_lock = threading.Lock()  # API requests run on several threads


@dataclass(frozen=True)
class SongPhrases:
    phrases: list[Phrase]
    edited: bool


def _read(song_dir: Path) -> dict[str, Any]:
    try:
        meta = json.loads((song_dir / PHRASES_FILE).read_text(encoding="utf-8"))
        _spans(meta["phrases"])
        return meta
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PhraseEditError(f"{PHRASES_FILE} unreadable in {song_dir}: {exc}", "This song needs preparing again.") from exc


def _write(song_dir: Path, meta: dict[str, Any]) -> None:
    path = song_dir / PHRASES_FILE
    tmp = path.with_suffix(".json.part")
    try:
        tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        tmp.replace(path)  # a render reading the file never sees half of it
    except OSError as exc:
        raise PhraseEditError(f"could not write {path}: {exc}") from exc


def _spans(rows: Sequence[dict[str, float]]) -> list[Phrase]:
    return [Phrase(float(r["start"]), float(r["end"])) for r in rows]


def _rows(phrases: Sequence[Phrase]) -> list[dict[str, float]]:
    return [{"start": p.start, "end": p.end} for p in phrases]


def load_phrases(song_dir: Path) -> SongPhrases:
    meta = _read(song_dir)
    return SongPhrases(_spans(meta["phrases"]), "detected" in meta)


def check_phrases(phrases: Sequence[Phrase], count: int, song_length: float | None) -> None:
    """Raise ``PhraseEditError`` unless these can replace ``count`` phrases."""
    if len(phrases) != count:
        raise PhraseEditError(
            f"got {len(phrases)} phrases, song has {count}",
            "These phrases don't match the song. Please reload the page and try again.",
        )
    for i, p in enumerate(phrases):
        if p.length < MIN_PHRASE_SECONDS - _EPS:
            raise PhraseEditError(
                f"phrase {i} is {p.length:.3f}s", f"Phrase {i + 1} is too short. Keep it at least half a second long."
            )
        if i and p.start < phrases[i - 1].end - _EPS:
            raise PhraseEditError(f"phrase {i} overlaps the one before", f"Phrases {i} and {i + 1} overlap.")
    if phrases and song_length is not None and phrases[-1].end > song_length + _EPS:
        raise PhraseEditError(
            f"phrase end {phrases[-1].end} beyond song end {song_length}", "The last phrase ends after the song does."
        )


def save_phrases(song_dir: Path, phrases: Sequence[Phrase], song_length: float | None) -> SongPhrases:
    """Replace the song's phrases with the user's, keeping the detected ones."""
    phrases = [Phrase(round(p.start, 3), round(p.end, 3)) for p in phrases]
    with _write_lock:
        meta = _read(song_dir)
        detected = _spans(meta.get("detected", meta["phrases"]))
        if song_length is not None and detected:
            # the stems can run a few ms longer than the length the source reported
            song_length = max(song_length, detected[-1].end)
        check_phrases(phrases, len(detected), song_length)
        if phrases == detected:
            meta.pop("detected", None)
        else:
            meta["detected"] = _rows(detected)
        meta["phrases"] = _rows(phrases)
        _write(song_dir, meta)
    return SongPhrases(phrases, "detected" in meta)


def reset_phrases(song_dir: Path) -> SongPhrases:
    """Bring back the phrases ``AnalyseStage`` found."""
    with _write_lock:
        meta = _read(song_dir)
        if "detected" in meta:
            meta["phrases"] = meta.pop("detected")
            _write(song_dir, meta)
    return SongPhrases(_spans(meta["phrases"]), False)
