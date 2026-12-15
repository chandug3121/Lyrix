"""Turn the synthetic guide vocal into the original singer's voice.

* ``VoiceConverter`` is the interface: ``convert(guide, reference)``
  returns the guide re-sung in the reference's voice, same length and
  sample rate as the guide, mono.
* ``SeedVcConverter`` runs Seed-VC's singing model (44.1 kHz, F0
  conditioned, so the guide's melody is kept). Zero-shot: it copies the
  voice from ``reference.wav`` without any training. Two ways to run it:

  - ``mode="inprocess"`` imports ``SeedVCWrapper`` from a Seed-VC checkout
    and keeps the models on the GPU between songs (fast; what the
    ``ModelRegistry`` warms up at startup);
  - ``mode="subprocess"`` calls the checkout's ``inference.py`` for each
    conversion, which needs no Seed-VC imports in this process (slower,
    since the models load every time, but isolates crashes and CUDA OOM).

* ``SegmentConverter`` wraps any converter so only the sung stretches of
  a song-length guide are converted (silence in between is skipped),
  which is most of the speed-up the 3-minute budget needs.

torch and Seed-VC are only touched inside ``SeedVcConverter``; tests fake
the model and the subprocess.
"""

from __future__ import annotations

import inspect
import logging
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Sequence

import numpy as np

from ..audio import load_audio, resample, rms
from ..domain.errors import ConversionError
from ..domain.values import AudioClip

log = logging.getLogger(__name__)

SEEDVC_SR = 44100  # the F0-conditioned singing model works at 44.1 kHz
MAX_REFERENCE_SECONDS = 25.0  # Seed-VC only listens to the first 25 s

Mode = Literal["inprocess", "subprocess"]
Runner = Callable[[list[str], Path, float], None]
AudioSaver = Callable[[AudioClip, Path], Path]
AudioLoader = Callable[[Path, int], AudioClip]


def _default_saver(clip: AudioClip, path: Path) -> Path:
    return clip.save(path)


def _default_loader(path: Path, sr: int) -> AudioClip:
    return load_audio(path, sr=sr, channels=1)


def _run_subprocess(args: list[str], cwd: Path, timeout: float) -> None:
    try:
        done = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise ConversionError(f"seed-vc timed out after {timeout:.0f}s", "Voice conversion took too long. Please retry.") from exc
    except OSError as exc:
        raise ConversionError(f"could not start seed-vc: {exc}") from exc
    if done.returncode != 0:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-5:]
        raise ConversionError(f"seed-vc exited with {done.returncode}: {' | '.join(tail)}")


def fit_length(x: np.ndarray, n: int) -> np.ndarray:
    """Pad with silence or cut so a 1-D signal has exactly ``n`` samples."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size < n:
        return np.pad(x, (0, n - x.size))
    return x[:n]


def _drain(result: Any) -> Any:
    """``SeedVCWrapper.convert_voice`` is a generator even without streaming:
    the full audio comes back as the generator's return value."""
    if not inspect.isgenerator(result):
        return result
    last = None
    try:
        while True:
            last = next(result)
    except StopIteration as stop:
        if stop.value is not None:
            return stop.value
    # Streaming mode yields (mp3_bytes, (sr, audio)); keep the final audio.
    if isinstance(last, tuple) and len(last) == 2 and isinstance(last[1], tuple):
        return last[1][1]
    return last


class VoiceConverter(ABC):
    name: str = "converter"

    @abstractmethod
    def convert(self, guide: AudioClip, reference: AudioClip) -> AudioClip:
        """Guide in the reference's voice; same rate and length as ``guide``, mono.

        Raise ``ConversionError`` on failure.
        """


@dataclass(frozen=True)
class SeedVcOptions:
    steps: int = 25
    cfg_rate: float = 0.7
    semitones: int = 0
    fp16: bool = True
    checkpoint: Path | None = None
    config: Path | None = None


class SeedVcConverter(VoiceConverter):
    name = "seed-vc"

    def __init__(
        self,
        repo_dir: Path | None = None,
        mode: Mode = "inprocess",
        device: str = "cuda",
        options: SeedVcOptions | None = None,
        python: str | None = None,
        timeout: float = 600.0,
        runner: Runner | None = None,
        saver: AudioSaver | None = None,
        loader: AudioLoader | None = None,
        model_factory: Callable[[], Any] | None = None,
    ) -> None:
        if mode not in ("inprocess", "subprocess"):
            raise ValueError(f"unknown seed-vc mode {mode!r}")
        self.repo_dir = Path(repo_dir) if repo_dir else None
        self.mode = mode
        self.device = device
        self.options = options or SeedVcOptions()
        self.python = python or sys.executable
        self.timeout = timeout
        self.runner = runner or _run_subprocess
        self.saver = saver or _default_saver
        self.loader = loader or _default_loader
        self._model_factory = model_factory
        self._model: Any = None

    # -- model plumbing --------------------------------------------------

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _require_repo(self) -> Path:
        if self.repo_dir is None or not self.repo_dir.is_dir():
            raise ConversionError(
                f"seed-vc checkout not found at {self.repo_dir}",
                "The singer's-voice engine isn't set up on this server.",
            )
        return self.repo_dir

    def _create_model(self) -> Any:
        repo = str(self._require_repo())
        if repo not in sys.path:
            sys.path.insert(0, repo)
        try:
            import torch
            from seed_vc_wrapper import SeedVCWrapper
        except ImportError as exc:
            raise ConversionError(f"seed-vc import failed: {exc}", "The singer's-voice engine isn't set up on this server.") from exc
        return SeedVCWrapper(device=torch.device(self.device))

    def load(self) -> Any:
        """Load the in-process model once; subprocess mode only checks the checkout."""
        if self.mode == "subprocess":
            self._require_repo()
            return None
        if self._model is None:
            factory = self._model_factory or self._create_model
            try:
                self._model = factory()
            except ConversionError:
                raise
            except Exception as exc:  # CUDA OOM, missing weights, ...
                raise ConversionError(f"seed-vc failed to load: {exc}") from exc
        return self._model

    # -- conversion ------------------------------------------------------

    def _infer_inprocess(self, source: Path, target: Path) -> np.ndarray:
        model = self.load()
        o = self.options
        out = model.convert_voice(
            str(source),
            str(target),
            diffusion_steps=o.steps,
            length_adjust=1.0,
            inference_cfg_rate=o.cfg_rate,
            f0_condition=True,
            auto_f0_adjust=False,
            pitch_shift=o.semitones,
            stream_output=False,
        )
        return np.asarray(_drain(out), dtype=np.float32).reshape(-1)

    def subprocess_args(self, source: Path, target: Path, out_dir: Path) -> list[str]:
        o = self.options
        args = [
            self.python, "inference.py",
            "--source", str(source),
            "--target", str(target),
            "--output", str(out_dir),
            "--diffusion-steps", str(o.steps),
            "--length-adjust", "1.0",
            "--inference-cfg-rate", str(o.cfg_rate),
            "--f0-condition", "True",
            "--auto-f0-adjust", "False",
            "--semi-tone-shift", str(o.semitones),
            "--fp16", str(o.fp16),
        ]  # fmt: skip
        if o.checkpoint:
            args += ["--checkpoint", str(o.checkpoint)]
        if o.config:
            args += ["--config", str(o.config)]
        return args

    def _infer_subprocess(self, source: Path, target: Path, out_dir: Path) -> np.ndarray:
        repo = self._require_repo()
        out_dir.mkdir(parents=True, exist_ok=True)
        self.runner(self.subprocess_args(source, target, out_dir), repo, self.timeout)
        made = sorted(out_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime)
        if not made:
            raise ConversionError("seed-vc wrote no output file")
        return self.loader(made[-1], SEEDVC_SR).mono().samples[:, 0]

    def convert(self, guide: AudioClip, reference: AudioClip) -> AudioClip:
        if guide.frames == 0:
            raise ConversionError("empty guide")
        if reference.duration < 1.0 or rms(reference.samples) < 1e-4:
            raise ConversionError("reference voice sample is too short or silent", "We couldn't get a clear sample of the singer's voice.")
        ref = reference.mono().slice(0, MAX_REFERENCE_SECONDS)
        with tempfile.TemporaryDirectory(prefix="lyrix-seedvc-") as tmp:
            tmpdir = Path(tmp)
            source = self.saver(AudioClip(resample(guide.mono().samples, guide.sr, SEEDVC_SR), SEEDVC_SR), tmpdir / "source.wav")
            target = self.saver(AudioClip(resample(ref.samples, ref.sr, SEEDVC_SR), SEEDVC_SR), tmpdir / "reference.wav")
            try:
                if self.mode == "inprocess":
                    out = self._infer_inprocess(source, target)
                else:
                    out = self._infer_subprocess(source, target, tmpdir / "out")
            except ConversionError:
                raise
            except Exception as exc:
                raise ConversionError(f"seed-vc failed: {exc}") from exc
        if out.size == 0 or not np.all(np.isfinite(out)):
            raise ConversionError("seed-vc returned empty or invalid audio")
        back = resample(out, SEEDVC_SR, guide.sr)
        return AudioClip(fit_length(back, guide.frames), guide.sr)


# -- convert only the sung parts ------------------------------------------


@dataclass(frozen=True)
class Segment:
    start: float
    end: float

    @property
    def length(self) -> float:
        return self.end - self.start


def sung_segments(
    spans: Iterable[tuple[float, float]],
    duration: float,
    pad: float = 0.15,
    join_gap: float = 0.6,
    max_length: float = 30.0,
) -> list[Segment]:
    """Padded, merged stretches to convert.

    Spans closer than ``join_gap`` are converted together (one model call
    instead of two, and no seam in a held breath), but a segment never
    grows past ``max_length`` seconds, which keeps each Seed-VC call in its
    30 s context window. Longer single spans are split into equal parts.
    """
    padded = sorted(
        (max(0.0, a - pad), min(duration, b + pad)) for a, b in spans if b > a and a < duration and b > 0
    )
    merged: list[list[float]] = []
    for a, b in padded:
        if merged and a - merged[-1][1] <= join_gap:
            last = merged[-1]
            if max(b, last[1]) - last[0] <= max_length:
                last[1] = max(last[1], b)
                continue
            a = max(a, last[1])  # too long together: start where the last one ends
            if b <= a:
                continue
        merged.append([a, b])
    out: list[Segment] = []
    for a, b in merged:
        parts = max(1, int(np.ceil((b - a) / max_length - 1e-9)))
        step = (b - a) / parts
        out += [Segment(a + k * step, a + (k + 1) * step) for k in range(parts)]
    return out


class SegmentConverter(VoiceConverter):
    """Convert only ``segments`` of a long guide; everything else stays silent.

    Segment edges get a short fade so they join the silence smoothly.
    """

    def __init__(self, inner: VoiceConverter, fade: float = 0.02) -> None:
        self.inner = inner
        self.fade = fade

    @property
    def name(self) -> str:  # type: ignore[override]
        return self.inner.name

    def convert_segments(
        self,
        guide: AudioClip,
        reference: AudioClip,
        segments: Sequence[Segment],
        report: Callable[[float], None] | None = None,
    ) -> AudioClip:
        report = report or (lambda pct: None)
        mono = guide.mono()
        out = np.zeros(mono.frames, dtype=np.float32)
        total = sum(s.length for s in segments) or 1.0
        done = 0.0
        for seg in segments:
            a = max(0, int(round(seg.start * guide.sr)))
            b = min(mono.frames, int(round(seg.end * guide.sr)))
            if b > a:
                piece = AudioClip(mono.samples[a:b, 0], guide.sr)
                if rms(piece.samples) >= 1e-5:  # nothing sung here after all
                    sung = self.inner.convert(piece, reference)
                    if sung.sr != guide.sr or sung.frames != b - a:
                        sung = AudioClip(fit_length(resample(sung.samples[:, 0], sung.sr, guide.sr), b - a), guide.sr)
                    x = sung.samples[:, 0].copy()
                    n = min(int(self.fade * guide.sr), x.size // 4)
                    if n > 0:
                        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
                        x[:n] *= ramp
                        x[-n:] *= ramp[::-1]
                    out[a:b] += x
            done += seg.length
            report(100 * done / total)
        return AudioClip(out, guide.sr)

    def convert(self, guide: AudioClip, reference: AudioClip) -> AudioClip:
        return self.convert_segments(guide, reference, [Segment(0.0, guide.duration)])
