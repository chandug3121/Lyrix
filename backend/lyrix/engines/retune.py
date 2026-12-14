"""Put spoken Telugu on the singer's tune with the WORLD vocoder.

``WorldRetuner.sing(speech, f0)``:

1. trims silence off the TTS line and analyses it with WORLD (DIO +
   StoneMask pitch, CheapTrick spectral envelope, D4C aperiodicity);
2. stretches the envelope and aperiodicity in time so the words fill the
   phrase exactly (one WORLD frame per melody frame);
3. replaces the speech's pitch with the singer's melody. Short unvoiced
   gaps in the melody (consonants, breaths) are bridged and the contour
   lightly smoothed so held notes don't wobble. Frames where the speech
   itself is unvoiced (s, t, k ...) stay unvoiced so the words stay clear;
4. resynthesises. The result has the right words, timing and tune but a
   synthetic voice, which Seed-VC replaces with the singer's later.

pyworld is imported lazily (or passed in, for tests).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..audio import resample
from ..domain.errors import TtsError
from ..domain.values import AudioClip

RETUNE_SR = 22050
FRAME_PERIOD_MS = 10.0


def trim_silence(x: np.ndarray, sr: int, threshold_db: float = -40.0) -> np.ndarray:
    """Drop leading and trailing frames more than ``threshold_db`` below the peak frame."""
    h = max(1, sr // 100)
    n = x.shape[0] // h
    if n == 0:
        return x
    frames = x[: n * h].reshape(n, h).astype(np.float64)
    db = 20 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-9)
    loud = np.flatnonzero(db > db.max() + threshold_db)
    return x[loud[0] * h : (loud[-1] + 1) * h]


def stretch_frames(m: np.ndarray, n: int) -> np.ndarray:
    """Linearly resample a (frames, bins) matrix to ``n`` frames."""
    if m.shape[0] == n:
        return m
    if m.shape[0] == 1:
        return np.repeat(m, n, axis=0)
    src = np.linspace(0, m.shape[0] - 1, n)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, m.shape[0] - 1)
    w = (src - lo)[:, None]
    return m[lo] * (1 - w) + m[hi] * w


def fill_unvoiced(f0: np.ndarray) -> np.ndarray:
    """Interpolate across 0 Hz frames (holding the ends) so notes join up."""
    f0 = np.asarray(f0, dtype=np.float64).copy()
    voiced = f0 > 0
    if voiced.any() and not voiced.all():
        idx = np.arange(f0.size)
        f0[~voiced] = np.interp(idx[~voiced], idx[voiced], f0[voiced])
    return f0


def smooth(f0: np.ndarray, frames: int = 5) -> np.ndarray:
    """Moving average in the log domain (so it averages in semitones)."""
    if frames <= 1 or f0.size < frames or not (f0 > 0).all():
        return f0
    pad = frames // 2
    logf = np.pad(np.log(f0), pad, mode="edge")
    return np.exp(np.convolve(logf, np.ones(frames) / frames, mode="valid")[: f0.size])


def resample_f0(f0: np.ndarray, period_in: float, period_out: float) -> np.ndarray:
    """Re-grid a pitch contour to another frame period (each new frame takes the one it falls in; keeps 0s)."""
    f0 = np.asarray(f0, dtype=np.float64)
    if abs(period_in - period_out) < 1e-9 or f0.size == 0:
        return f0
    n = max(1, int(round(f0.size * period_in / period_out)))
    idx = np.minimum(np.floor(np.arange(n) * period_out / period_in + 1e-9).astype(int), f0.size - 1)
    return f0[idx]


class WorldRetuner:
    def __init__(
        self,
        sr: int = RETUNE_SR,
        frame_period_ms: float = FRAME_PERIOD_MS,
        smooth_frames: int = 5,
        peak: float = 0.8,
        world_module: Any = None,
    ) -> None:
        self.sr = sr
        self.frame_period_ms = frame_period_ms
        self.smooth_frames = smooth_frames
        self.peak = peak
        self._world = world_module

    @property
    def frame_period(self) -> float:
        return self.frame_period_ms / 1000.0

    def _module(self) -> Any:
        if self._world is None:
            try:
                import pyworld
            except ImportError as exc:
                raise TtsError("pyworld is not installed", "Guide vocal building isn't set up on this server.") from exc
            self._world = pyworld
        return self._world

    def target_f0(self, f0: np.ndarray, semitones: float = 0.0) -> np.ndarray:
        """The pitch the guide will sing: gaps bridged, smoothed, shifted."""
        melody = smooth(fill_unvoiced(f0), self.smooth_frames)
        return melody * (2.0 ** (semitones / 12.0))

    def sing(
        self,
        speech: AudioClip,
        f0: np.ndarray,
        frame_period: float | None = None,
        semitones: float = 0.0,
    ) -> AudioClip:
        """Stretch ``speech`` to ``len(f0)`` frames and sing it on ``f0`` (Hz, 0 = unvoiced).

        ``frame_period`` is the spacing of ``f0`` in seconds (default: the
        retuner's own 10 ms). The result is mono at ``self.sr`` and exactly
        as long as the contour.
        """
        f0 = resample_f0(np.asarray(f0, dtype=np.float64), frame_period or self.frame_period, self.frame_period)
        n = int(f0.size)
        length = int(round(n * self.frame_period * self.sr))
        silence = AudioClip(np.zeros(length, dtype=np.float32), self.sr)
        if n < 2:
            return silence
        x = resample(speech.mono().samples[:, 0], speech.sr, self.sr)
        x = trim_silence(x, self.sr).astype(np.float64)
        if x.size < self.sr // 20 or not np.any(x):
            return silence

        world = self._module()
        fp = self.frame_period_ms
        try:
            sf0, t = world.dio(x, self.sr, frame_period=fp)
            sf0 = world.stonemask(x, sf0, t, self.sr)
            sp = world.cheaptrick(x, sf0, t, self.sr)
            ap = world.d4c(x, sf0, t, self.sr)
        except Exception as exc:
            raise TtsError(f"WORLD analysis failed: {exc}") from exc
        sf0 = np.asarray(sf0, dtype=np.float64)

        sp_n = stretch_frames(np.asarray(sp, dtype=np.float64), n)
        ap_n = stretch_frames(np.asarray(ap, dtype=np.float64), n)
        speech_voiced = stretch_frames((sf0 > 0).astype(np.float64)[:, None], n)[:, 0] > 0.5

        melody = self.target_f0(f0, semitones)
        if not (melody > 0).any():
            # The singer is silent here (e.g. a timestamped line in a gap):
            # keep the speech's own stretched pitch.
            melody = fill_unvoiced(stretch_frames(sf0[:, None], n)[:, 0])
        new_f0 = np.where(speech_voiced, melody, 0.0)

        try:
            y = world.synthesize(
                np.ascontiguousarray(new_f0), np.ascontiguousarray(sp_n), np.ascontiguousarray(ap_n), self.sr, fp
            )
        except Exception as exc:
            raise TtsError(f"WORLD synthesis failed: {exc}") from exc
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        y = np.pad(y, (0, max(0, length - y.size)))[:length]
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 1e-9:
            y = y * (self.peak / peak)
        return AudioClip(y.astype(np.float32), self.sr)
