"""Small immutable value objects passed between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class AudioClip:
    """Float32 samples shaped (frames, channels) plus their sample rate."""

    samples: np.ndarray
    sr: int

    def __post_init__(self) -> None:
        if self.sr <= 0:
            raise ValueError("sample rate must be positive")
        s = np.asarray(self.samples, dtype=np.float32)
        if s.ndim == 1:
            s = s[:, None]
        if s.ndim != 2:
            raise ValueError("samples must be 1-D or (frames, channels)")
        object.__setattr__(self, "samples", s)

    @property
    def channels(self) -> int:
        return int(self.samples.shape[1])

    @property
    def frames(self) -> int:
        return int(self.samples.shape[0])

    @property
    def duration(self) -> float:
        return self.frames / self.sr

    @classmethod
    def load(cls, path: str | Path, sr: int | None = None, channels: int | None = None) -> "AudioClip":
        """Decode a file with ffmpeg (44.1 kHz stereo unless told otherwise)."""
        from .. import audio

        return audio.load_audio(path, sr or audio.SAMPLE_RATE, channels or audio.CHANNELS)

    def save(self, path: str | Path, tags: dict[str, str] | None = None) -> Path:
        """Encode with ffmpeg; the extension picks the format (.wav, .mp3)."""
        from .. import audio

        return audio.save_audio(self, path, tags=tags)

    def mono(self) -> "AudioClip":
        return AudioClip(self.samples.mean(axis=1), self.sr)

    def slice(self, start: float, end: float) -> "AudioClip":
        a = max(0, int(round(start * self.sr)))
        b = min(self.frames, max(a, int(round(end * self.sr))))
        return AudioClip(self.samples[a:b], self.sr)


@dataclass(frozen=True)
class Phrase:
    """A stretch of time where the original singer is singing."""

    start: float
    end: float

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"invalid phrase {self.start}-{self.end}")

    @property
    def length(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Melody:
    """Pitch contour of the original vocal: Hz per frame, 0 where unvoiced."""

    f0: np.ndarray
    frame_period: float  # seconds

    def slice(self, start: float, end: float) -> np.ndarray:
        a = max(0, int(round(start / self.frame_period)))
        b = max(a, int(round(end / self.frame_period)))
        return self.f0[a:b]

    def median_pitch(self) -> float | None:
        voiced = self.f0[self.f0 > 0]
        return float(np.median(voiced)) if voiced.size else None


@dataclass(frozen=True)
class LyricLine:
    """One parody line and the time span it should be sung in."""

    text: str
    start: float
    end: float

    @property
    def length(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Word:
    """One word the original singer sings, with when it starts and ends.

    ``score`` is the aligner's confidence (0 to 1) when it gives one.
    """

    text: str
    start: float
    end: float
    score: float | None = None

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"invalid word timing {self.start}-{self.end}")

    @property
    def middle(self) -> float:
        return (self.start + self.end) / 2


# Sung ranges overlap, but ~200 Hz splits most leads: male singers mostly
# sit below it, female singers above it.
VOICE_SPLIT_HZ = 200.0


class GuideVoice(str, Enum):
    """Which Telugu TTS voice to use for the guide vocal."""

    MALE = "male"
    FEMALE = "female"

    @classmethod
    def from_melody(cls, melody: Melody, split_hz: float = VOICE_SPLIT_HZ) -> "GuideVoice":
        """Pick the guide voice automatically from the singer's median pitch."""
        median = melody.median_pitch()
        if median is None:
            return cls.FEMALE
        return cls.FEMALE if median >= split_hz else cls.MALE
