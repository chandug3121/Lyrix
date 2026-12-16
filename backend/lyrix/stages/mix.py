"""Mix stage: the new vocal laid over the instrumental, as ``parody.mp3``.

1. Fit ``new_vocals.wav`` to the instrumental (rate, channels, length).
2. Match its loudness to the original vocal. Both are measured only where
   someone is singing, so the silence between lines doesn't skew the
   level. The user's ``vocal_gain_db`` (from the request) is added on top.
3. Add light reverb (a short synthetic room, numpy only) so the dry
   converted voice sits in the mix like the original did.
4. Sum with the instrumental and normalise the peak to -1 dBFS.
5. Encode a 192 kbps MP3 tagged with the title and as an AI parody.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from ..audio import resample
from ..domain.errors import MixError
from ..domain.models import StageName
from ..domain.values import AudioClip
from ..jobs.pipeline import JobContext, Stage
from .convert import NEW_VOCALS_FILE
from .separate import INSTRUMENTAL_FILE, VOCALS_FILE

PARODY_FILE = "parody.mp3"
PEAK_TARGET = 10 ** (-1.0 / 20)  # -1 dBFS
MAX_MATCH_DB = 12.0  # loudness matching never moves the vocal more than this

Report = Callable[[float], None]
TaggedSaver = Callable[[AudioClip, Path, dict], Path]


def db_to_gain(db: float) -> float:
    return float(10 ** (db / 20))


def active_rms(samples: np.ndarray, sr: int, window: float = 0.05, floor_db: float = -35.0) -> float:
    """RMS over the windows that are within ``floor_db`` of the loudest one,
    i.e. over the sung parts only. 0.0 for silence."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    n = max(1, int(window * sr))
    usable = x.size - x.size % n
    if usable == 0:
        return float(np.sqrt(np.mean(x**2))) if x.size else 0.0
    power = np.mean(x[:usable].reshape(-1, n) ** 2, axis=1)
    top = power.max()
    if top <= 1e-12:
        return 0.0
    loud = power[power >= top * 10 ** (floor_db / 10)]
    return float(np.sqrt(loud.mean()))


def fit_to(clip: AudioClip, sr: int, channels: int, frames: int) -> np.ndarray:
    """``clip`` resampled, with ``channels`` channels and exactly ``frames`` long."""
    x = resample(clip.samples, clip.sr, sr)
    if x.shape[1] != channels:
        x = np.repeat(x.mean(axis=1, keepdims=True), channels, axis=1)
    if x.shape[0] >= frames:
        return x[:frames].astype(np.float32, copy=False)
    pad = np.zeros((frames - x.shape[0], channels), dtype=np.float32)
    return np.concatenate([x, pad]).astype(np.float32, copy=False)


def fft_convolve(x: np.ndarray, h: np.ndarray, block: int = 1 << 16) -> np.ndarray:
    """Overlap-add convolution of 1-D ``x`` with a short ``h``; output len(x)."""
    if x.size == 0 or h.size == 0:
        return np.zeros_like(x)
    size = 1 << int(np.ceil(np.log2(block + h.size - 1)))
    H = np.fft.rfft(h, size)
    out = np.zeros(x.size + h.size - 1, dtype=np.float64)
    for a in range(0, x.size, block):
        seg = x[a : a + block]
        y = np.fft.irfft(np.fft.rfft(seg, size) * H, size)[: seg.size + h.size - 1]
        out[a : a + y.size] += y
    return out[: x.size].astype(np.float32)


@dataclass(frozen=True)
class Reverb:
    """A small, bright room: exponentially decaying noise after a pre-delay.

    Each channel gets its own noise (fixed seeds, so renders repeat
    exactly), which also widens the voice a little.
    """

    wet: float = 0.12
    decay: float = 0.9  # seconds to fall by 60 dB
    length: float = 0.8  # impulse response length, seconds
    pre_delay: float = 0.02
    seed: int = 7

    def impulse(self, sr: int, channel: int = 0) -> np.ndarray:
        n = max(1, int(self.length * sr))
        t = np.arange(n) / sr
        rng = np.random.default_rng(self.seed + channel)
        ir = rng.standard_normal(n) * np.power(10.0, -3.0 * t / self.decay)
        ir[: int(self.pre_delay * sr)] = 0.0
        energy = np.sqrt(np.sum(ir**2))
        return ir / energy if energy > 0 else ir

    def apply(self, x: np.ndarray, sr: int) -> np.ndarray:
        """``x`` shaped (frames, channels); dry/wet blend at constant length."""
        if self.wet <= 0:
            return x
        wet = np.stack(
            [fft_convolve(x[:, c].astype(np.float64), self.impulse(sr, c)) for c in range(x.shape[1])], axis=1
        )
        return ((1.0 - self.wet) * x + self.wet * wet).astype(np.float32)


def parody_tags(title: str) -> dict[str, str]:
    """ID3 tags that mark every file as an AI parody."""
    clean = " ".join((title or "").split()) or "LyriX parody"
    return {
        "title": f"{clean} (AI parody)",
        "genre": "Parody",
        "comment": "AI parody: new lyrics sung by an AI model of the original singer's voice. Made with LyriX.",
        "encoded_by": "LyriX",
        "ai_generated": "true",
    }


@dataclass(frozen=True)
class MixedParody:
    clip: AudioClip
    path: Path
    vocal_gain_db: float  # total gain applied to the new vocal (match + user)
    tags: dict[str, str]


def _save_tagged(clip: AudioClip, path: Path, tags: dict) -> Path:
    return clip.save(path, tags=tags)


class MixStage(Stage):
    name = StageName.MIX
    weight = 0.05

    def __init__(self, saver: TaggedSaver | None = None, reverb: Reverb | None = None) -> None:
        self.saver = saver or _save_tagged
        self.reverb = reverb if reverb is not None else Reverb()

    def run(self, ctx: JobContext) -> MixedParody:
        song = ctx.song_dir
        result = self.mix(
            new_vocals=ctx.clip(ctx.workdir / NEW_VOCALS_FILE),
            instrumental=ctx.clip(song / INSTRUMENTAL_FILE),
            original_vocals=ctx.clip(song / VOCALS_FILE),
            workdir=ctx.workdir,
            title=str(ctx.param("title") or ctx.meta.get("title") or "LyriX parody"),
            vocal_gain_db=float(ctx.param("vocal_gain_db", 0.0) or 0.0),
            report=ctx.reporter(self.name),
        )
        ctx.meta["output_path"] = str(result.path)
        return result

    def mix(
        self,
        new_vocals: AudioClip,
        instrumental: AudioClip,
        original_vocals: AudioClip,
        workdir: Path,
        title: str = "",
        vocal_gain_db: float = 0.0,
        report: Report | None = None,
    ) -> MixedParody:
        report = report or (lambda pct: None)
        if not -24.0 <= vocal_gain_db <= 24.0:
            raise MixError(f"vocal_gain_db {vocal_gain_db} out of range", "Vocal volume must be between -24 and 24 dB.")
        workdir.mkdir(parents=True, exist_ok=True)
        report(0)
        sr, channels, frames = instrumental.sr, instrumental.channels, instrumental.frames
        if frames == 0:
            raise MixError("instrumental is empty", "This song needs preparing again.")

        vocal = fit_to(new_vocals, sr, channels, frames)
        new_level = active_rms(vocal, sr)
        if new_level < 1e-5:
            raise MixError("new vocal is silent", "The new vocal came out silent. Please render again.")
        target = active_rms(original_vocals.samples, original_vocals.sr)
        match_db = 0.0
        if target > 1e-5:
            match_db = float(np.clip(20 * np.log10(target / new_level), -MAX_MATCH_DB, MAX_MATCH_DB))
        gain_db = match_db + vocal_gain_db
        vocal = vocal * db_to_gain(gain_db)
        report(30)

        vocal = self.reverb.apply(vocal, sr)
        report(70)

        mix = instrumental.samples + vocal
        peak = float(np.max(np.abs(mix)))
        if peak > 1e-6:
            mix = mix * (PEAK_TARGET / peak)
        clip = AudioClip(mix.astype(np.float32), sr)
        report(85)

        tags = parody_tags(title)
        path = self.saver(clip, workdir / PARODY_FILE, tags)
        report(100)
        return MixedParody(clip, path, round(gain_db, 2), tags)
