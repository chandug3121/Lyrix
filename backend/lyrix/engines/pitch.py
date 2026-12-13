"""Pitch (F0) tracking for the singer's melody.

``WorldPitchTracker`` uses the WORLD vocoder's DIO estimator refined by
StoneMask (pyworld, imported lazily). It runs on a 16 kHz mono copy of
the vocal, which keeps a five-minute song to a few seconds on a CPU, and
gives one value every 10 ms, 0 Hz where nobody is singing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..audio import resample
from ..domain.errors import AnalysisError
from ..domain.values import AudioClip, Melody

ANALYSIS_SR = 16000
FRAME_PERIOD_MS = 10.0


class PitchTracker(ABC):
    @abstractmethod
    def track(self, vocals: AudioClip) -> Melody:
        """Return the pitch contour of ``vocals``."""


class WorldPitchTracker(PitchTracker):
    def __init__(
        self,
        f0_floor: float = 70.0,
        f0_ceil: float = 1000.0,
        frame_period_ms: float = FRAME_PERIOD_MS,
        sr: int = ANALYSIS_SR,
    ) -> None:
        self.f0_floor = f0_floor
        self.f0_ceil = f0_ceil
        self.frame_period_ms = frame_period_ms
        self.sr = sr

    def track(self, vocals: AudioClip) -> Melody:
        try:
            import pyworld
        except ImportError as exc:
            raise AnalysisError("pyworld is not installed", "Melody analysis isn't set up on this server.") from exc
        x = resample(vocals.mono().samples[:, 0], vocals.sr, self.sr).astype(np.float64)
        f0, t = pyworld.dio(x, self.sr, f0_floor=self.f0_floor, f0_ceil=self.f0_ceil, frame_period=self.frame_period_ms)
        f0 = pyworld.stonemask(x, f0, t, self.sr)
        return Melody(np.asarray(f0, dtype=np.float64), self.frame_period_ms / 1000.0)
