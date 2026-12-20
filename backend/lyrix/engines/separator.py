"""Split a song into the singer's vocal and everything else.

* ``Separator`` is the interface the pipeline talks to.
* ``DemucsSeparator`` runs Meta's open-source Demucs (``htdemucs``) in
  process. torch and demucs are imported lazily and the model is loaded
  once, then reused for every song (``ModelRegistry`` owns it).
* ``CentreCancelSeparator`` is the dependency-free fallback. Lead vocals
  are usually mixed dead centre, so the side signal (left minus right)
  is almost vocal-free; the centred low end (bass, kick) is added back
  with a low-pass filter. The vocal estimate is the song minus that.
* ``FallbackSeparator`` tries Demucs and drops to centre-cancel when
  Demucs isn't installed or fails (e.g. the GPU runs out of memory).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, NamedTuple

import numpy as np

from ..audio import resample, rms
from ..domain.errors import SeparationError
from ..domain.values import AudioClip

log = logging.getLogger(__name__)


class Separation(NamedTuple):
    """Unpacks as ``vocals, instrumental``; both match the song's rate and channels."""

    vocals: AudioClip
    instrumental: AudioClip


class Separator(ABC):
    """Song in, vocals and instrumental out."""

    name: str = "separator"

    @abstractmethod
    def separate(self, clip: AudioClip) -> Separation:
        """Raise ``SeparationError`` when the song can't be split."""


def lowpass(x: np.ndarray, cutoff: float, sr: int) -> np.ndarray:
    """Zero-phase FFT low-pass along axis 0 with a soft linear roll-off."""
    n = x.shape[0]
    if n == 0:
        return x.astype(np.float32)
    spec = np.fft.rfft(x, axis=0)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    width = cutoff * 0.5
    gain = np.clip((cutoff + width - freqs) / (2 * width), 0.0, 1.0)
    if x.ndim == 2:
        gain = gain[:, None]
    return np.fft.irfft(spec * gain, n=n, axis=0).astype(np.float32)


class CentreCancelSeparator(Separator):
    name = "centre-cancel"

    def __init__(self, bass_cutoff: float = 160.0) -> None:
        self.bass_cutoff = bass_cutoff

    def separate(self, clip: AudioClip) -> Separation:
        s = clip.samples
        if clip.channels < 2 or np.allclose(s[:, 0], s[:, 1], atol=1e-6):
            raise SeparationError(
                "centre-cancel needs a real stereo mix",
                "This song is mono, so its vocals can't be split without Demucs.",
            )
        left, right = s[:, 0], s[:, 1]
        mid, side = (left + right) * 0.5, (left - right) * 0.5
        bass = lowpass(mid, self.bass_cutoff, clip.sr)
        inst = np.stack([side + bass, -side + bass], axis=1)
        # Cancelling the centre also loses level; bring it back towards the
        # original loudness, but never by more than 4x (12 dB).
        target, got = rms(s[:, :2]), rms(inst)
        if got > 1e-9:
            inst = inst * min(target / got, 4.0)
        inst = inst.astype(np.float32)
        # What was cancelled: the centre above the bass cutoff.
        vocals = np.repeat((mid - bass)[:, None], clip.channels, axis=1)
        if clip.channels > 2:
            inst = np.concatenate([inst, s[:, 2:]], axis=1)
        return Separation(AudioClip(vocals, clip.sr), AudioClip(inst, clip.sr))


class DemucsSeparator(Separator):
    """Demucs, loaded lazily on first use and kept for later songs."""

    name = "demucs"

    def __init__(
        self,
        device: str = "cuda",
        model_name: str = "htdemucs",
        shifts: int = 0,
        overlap: float = 0.25,
        segment: float | None = None,
    ) -> None:
        self.device = device
        self.model_name = model_name
        self.shifts = shifts
        self.overlap = overlap
        self.segment = segment  # None: the model's own chunk length
        self._model: Any = None

    @staticmethod
    def available() -> bool:
        try:
            import demucs  # noqa: F401
            import torch  # noqa: F401
        except ImportError:
            return False
        return True

    # -- model plumbing (swapped out in tests) -------------------------

    def load(self) -> Any:
        """Load the model once; later calls return the cached model."""
        if self._model is None:
            try:
                from demucs.pretrained import get_model
            except ImportError as exc:
                raise SeparationError("demucs is not installed", "Vocal separation isn't set up on this server.") from exc
            model = get_model(self.model_name)
            model.eval()
            self._model = model
        return self._model

    def _run_model(self, model: Any, mix: np.ndarray) -> np.ndarray:
        """(channels, frames) normalised mix -> (sources, channels, frames)."""
        import torch
        from demucs.apply import apply_model

        wav = torch.from_numpy(np.ascontiguousarray(mix, dtype=np.float32))
        with torch.no_grad():
            out = apply_model(model, wav[None], **self.apply_options())[0]
        return out.cpu().numpy()

    def apply_options(self) -> dict[str, Any]:
        """Keyword arguments for ``demucs.apply.apply_model``."""
        opts: dict[str, Any] = {
            "device": self.device,
            "shifts": self.shifts,
            "split": True,
            "overlap": self.overlap,
            "progress": False,
        }
        if self.segment is not None:
            opts["segment"] = self.segment
        return opts

    # -- interface -----------------------------------------------------

    def separate(self, clip: AudioClip) -> Separation:
        model = self.load()
        model_sr = int(getattr(model, "samplerate", clip.sr))
        model_ch = int(getattr(model, "audio_channels", 2))
        sources = list(getattr(model, "sources", ["drums", "bass", "other", "vocals"]))
        if "vocals" not in sources:
            raise SeparationError(f"model {self.model_name} has no vocals stem")

        s = clip.samples
        if clip.channels != model_ch:
            s = np.repeat(s.mean(axis=1, keepdims=True), model_ch, axis=1)
        s = resample(s, clip.sr, model_sr)
        # Demucs expects the mix normalised by its mono mean/std.
        ref = s.mean(axis=1)
        mean, std = float(ref.mean()), float(ref.std()) or 1.0
        try:
            out = self._run_model(model, ((s - mean) / std).T)
        except SeparationError:
            raise
        except Exception as exc:  # CUDA OOM, bad weights, ...
            raise SeparationError(f"demucs failed: {exc}") from exc
        out = np.asarray(out, dtype=np.float32) * std + mean

        vocals = out[sources.index("vocals")].T
        inst = (out.sum(axis=0) - out[sources.index("vocals")]).T
        vocals, inst = self._fit(vocals, clip, model_sr), self._fit(inst, clip, model_sr)
        return Separation(AudioClip(vocals, clip.sr), AudioClip(inst, clip.sr))

    @staticmethod
    def _fit(x: np.ndarray, clip: AudioClip, model_sr: int) -> np.ndarray:
        """Back to the song's rate, length and channel count."""
        x = resample(x, model_sr, clip.sr)
        if x.shape[0] < clip.frames:
            x = np.pad(x, ((0, clip.frames - x.shape[0]), (0, 0)))
        x = x[: clip.frames]
        if x.shape[1] != clip.channels:
            x = np.repeat(x.mean(axis=1, keepdims=True), clip.channels, axis=1)
        return x


class FallbackSeparator(Separator):
    """Use ``primary``; on any separation failure use ``fallback`` instead.

    ``last_used`` names the engine that produced the latest result so the
    job log can say when the lower-quality path was taken.
    """

    def __init__(self, primary: Separator, fallback: Separator) -> None:
        self.primary = primary
        self.fallback = fallback
        self.last_used: str | None = None

    @property
    def name(self) -> str:  # type: ignore[override]
        return self.last_used or self.primary.name

    def separate(self, clip: AudioClip) -> Separation:
        try:
            result = self.primary.separate(clip)
            self.last_used = self.primary.name
            return result
        except SeparationError as exc:
            log.warning("%s failed (%s); falling back to %s", self.primary.name, exc, self.fallback.name)
        result = self.fallback.separate(clip)
        self.last_used = self.fallback.name
        return result


def default_separator(device: str = "cuda", **demucs_options: Any) -> Separator:
    """Demucs when installed, centre-cancel otherwise or when Demucs fails.

    ``demucs_options`` go to ``DemucsSeparator`` (model_name, shifts,
    overlap, segment)."""
    return FallbackSeparator(DemucsSeparator(device, **demucs_options), CentreCancelSeparator())
