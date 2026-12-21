"""Word-level timing of the original vocal.

* ``WordTimer`` is the interface the analyse stage talks to: vocal in,
  ``Word``s (text, start, end) out.
* ``WhisperXTimer`` runs WhisperX: faster-whisper transcribes the Telugu
  vocal, then a wav2vec2 CTC model (``anuragshas/wav2vec2-large-xlsr-53-telugu``,
  WhisperX's default for ``te``) force-aligns each transcribed word to the
  audio. whisperx (and torch under it) is imported lazily and both models
  are loaded once, then reused for every song (``ModelRegistry`` owns it).

The transcript itself is never shown or used: Whisper's Telugu spelling
is often rough, but the aligner still finds where each sung word sits,
which is all LyriX needs to place the parody lines.
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from ..audio import resample
from ..domain.errors import WordTimingError
from ..domain.values import AudioClip, Word

log = logging.getLogger(__name__)

WHISPER_SR = 16000


class WordTimer(ABC):
    """Vocal in, timed words out (in song order)."""

    name: str = "word-timer"

    @abstractmethod
    def time_words(self, vocals: AudioClip) -> list[Word]:
        """Raise ``WordTimingError`` when the words can't be timed."""


def words_from_aligned(result: Any, duration: float | None = None) -> list[Word]:
    """Turn WhisperX's ``align`` output into sorted ``Word``s.

    Words WhisperX couldn't place (no ``start``/``end``, e.g. digits the
    aligner has no characters for) are dropped, as are empty ones.
    """
    rows: list[Any] = []
    if isinstance(result, dict):
        rows = result.get("word_segments") or [w for seg in result.get("segments") or [] for w in seg.get("words") or []]
    words: list[Word] = []
    for row in rows:
        text = str(row.get("word", "")).strip()
        start, end = row.get("start"), row.get("end")
        if not text or start is None or end is None:
            continue
        start, end = float(start), float(end)
        if math.isnan(start) or math.isnan(end):
            continue
        start = max(0.0, start)
        if duration is not None:
            start, end = min(start, duration), min(end, duration)
        end = max(end, start)
        score = row.get("score")
        score = None if score is None or math.isnan(float(score)) else round(float(score), 3)
        words.append(Word(text, round(start, 3), round(end, 3), score))
    return sorted(words, key=lambda w: (w.start, w.end))


class WhisperXTimer(WordTimer):
    """WhisperX transcription plus forced alignment, loaded on first use."""

    name = "whisperx"

    def __init__(
        self,
        device: str = "cuda",
        model_name: str = "large-v3",
        language: str = "te",
        compute_type: str | None = None,
        batch_size: int = 8,
        align_model: str | None = None,
    ) -> None:
        self.device = device
        self.model_name = model_name
        self.language = language
        # float16 is the fast path on the GPU; CPUs can't do it, int8 can.
        self.compute_type = compute_type or ("float16" if device == "cuda" else "int8")
        self.batch_size = batch_size
        self.align_model = align_model  # None: WhisperX's default for the language
        self._asr: Any = None
        self._aligner: Any = None
        self._align_meta: Any = None

    @staticmethod
    def available() -> bool:
        try:
            import whisperx  # noqa: F401
        except ImportError:
            return False
        return True

    # -- model plumbing (swapped out in tests) -------------------------

    def load(self) -> None:
        """Load both models once; later calls do nothing."""
        if self._asr is not None and self._aligner is not None:
            return
        try:
            import whisperx
        except ImportError as exc:
            raise WordTimingError("whisperx is not installed", "Word timing isn't set up on this server.") from exc
        if self._asr is None:
            self._asr = whisperx.load_model(
                self.model_name, self.device, compute_type=self.compute_type, language=self.language
            )
        if self._aligner is None:
            self._aligner, self._align_meta = whisperx.load_align_model(
                language_code=self.language, device=self.device, model_name=self.align_model
            )

    def _transcribe(self, audio: np.ndarray) -> list[dict[str, Any]]:
        result = self._asr.transcribe(audio, batch_size=self.batch_size, language=self.language)
        return list(result.get("segments") or [])

    def _align(self, segments: list[dict[str, Any]], audio: np.ndarray) -> Any:
        import whisperx

        return whisperx.align(segments, self._aligner, self._align_meta, audio, self.device, return_char_alignments=False)

    # -- interface -----------------------------------------------------

    def time_words(self, vocals: AudioClip) -> list[Word]:
        self.load()
        audio = resample(vocals.mono().samples[:, 0], vocals.sr, WHISPER_SR).astype(np.float32)
        try:
            segments = self._transcribe(audio)
            if not segments:
                return []
            aligned = self._align(segments, audio)
        except WordTimingError:
            raise
        except Exception as exc:  # CUDA OOM, a bad download, ...
            raise WordTimingError(f"whisperx failed: {exc}") from exc
        words = words_from_aligned(aligned, vocals.duration)
        log.info("whisperx timed %d words in %d segments", len(words), len(segments))
        return words
