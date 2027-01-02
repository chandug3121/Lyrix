"""Audio file I/O through ffmpeg.

Every clip inside LyriX is float32 samples shaped (frames, channels).
Decoding always resamples to one fixed rate and channel count, so the
stages can mix their outputs without resampling surprises.

ffmpeg is called as a subprocess through a small ``FfmpegRunner`` so tests
can swap in a fake when ffmpeg is not installed.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Protocol

import numpy as np

from .domain.errors import AudioError
from .domain.values import AudioClip

SAMPLE_RATE = 44100
CHANNELS = 2
MP3_BITRATE = "192k"


class FfmpegRunner(Protocol):
    def __call__(self, args: list[str], stdin: bytes | None = None) -> bytes:
        """Run ffmpeg with ``args`` (without the binary) and return stdout."""


def rms(samples: np.ndarray) -> float:
    """Root-mean-square level of any array of samples (0.0 when empty)."""
    x = np.asarray(samples, dtype=np.float64)
    return float(np.sqrt(np.mean(x**2))) if x.size else 0.0


def resample(samples: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Linear-interpolation resampler along axis 0.

    Good enough for analysis and for feeding models that want another rate;
    final mixes never go through it.
    """
    x = np.asarray(samples)
    if sr_in == sr_out or x.shape[0] == 0:
        return x.astype(np.float32, copy=False)
    n_out = max(1, int(round(x.shape[0] * sr_out / sr_in)))
    t_out = np.linspace(0, x.shape[0] - 1, n_out)
    t_in = np.arange(x.shape[0])
    if x.ndim == 1:
        return np.interp(t_out, t_in, x).astype(np.float32)
    cols = [np.interp(t_out, t_in, x[:, c]) for c in range(x.shape[1])]
    return np.stack(cols, axis=1).astype(np.float32)


def find_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise AudioError(
            "ffmpeg is not installed or not on PATH",
            "The server is missing ffmpeg. Install it and restart LyriX.",
        )
    return path


def run_ffmpeg(args: list[str], stdin: bytes | None = None) -> bytes:
    """Default runner: call the real ffmpeg binary."""
    proc = subprocess.run([find_ffmpeg(), "-v", "error", *args], input=stdin, capture_output=True)
    if proc.returncode != 0:
        tail = proc.stderr.decode(errors="replace").strip().splitlines()[-3:]
        raise AudioError("ffmpeg failed: " + " | ".join(tail))
    return proc.stdout


def _parse_wav(raw: bytes) -> tuple[int, np.ndarray]:
    """Read (channels, float32 samples) from ffmpeg's piped float WAV.

    When ffmpeg writes to a pipe it can't seek back to fill in chunk sizes,
    so the data chunk is taken as "everything after its header".
    """
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise AudioError("ffmpeg did not return a WAV stream")
    pos, channels = 12, 0
    while pos + 8 <= len(raw):
        chunk, size = raw[pos : pos + 4], int.from_bytes(raw[pos + 4 : pos + 8], "little")
        body = pos + 8
        if chunk == b"fmt ":
            channels = int.from_bytes(raw[body + 2 : body + 4], "little")
        elif chunk == b"data":
            if not channels:
                raise AudioError("WAV stream has no format chunk")
            data = raw[body:]
            if size not in (0, 0xFFFFFFFF) and size <= len(data):
                data = data[:size]
            data = data[: len(data) - len(data) % 4]
            return channels, np.frombuffer(data, dtype=np.float32)
        pos = body + size + (size & 1)
    raise AudioError("WAV stream has no data chunk")


def wav_duration(path: str | Path) -> float:
    """Seconds of audio in a WAV file, from its header (nothing is decoded)."""
    path = Path(path)
    try:
        total = path.stat().st_size
        with path.open("rb") as f:
            head = f.read(12)
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:] != b"WAVE":
                raise AudioError(f"{path} is not a WAV file")
            sr = frame_bytes = 0
            while len(chunk := f.read(8)) == 8:
                size, body = int.from_bytes(chunk[4:], "little"), f.tell()
                if chunk[:4] == b"fmt ":
                    fmt = f.read(16)
                    sr, frame_bytes = int.from_bytes(fmt[4:8], "little"), int.from_bytes(fmt[12:14], "little")
                elif chunk[:4] == b"data":
                    if not sr or not frame_bytes:
                        break
                    return min(size, total - body) // frame_bytes / sr  # size is 0xFFFFFFFF in a piped WAV
                f.seek(body + size + (size & 1))
    except OSError as exc:
        raise AudioError(f"could not read {path}: {exc}") from exc
    raise AudioError(f"{path} has no readable audio chunk")


def load_audio(
    path: str | Path,
    sr: int = SAMPLE_RATE,
    channels: int = CHANNELS,
    runner: FfmpegRunner = run_ffmpeg,
) -> AudioClip:
    """Decode any audio or video file ffmpeg understands.

    Mono sources are copied to every channel at full level (ffmpeg's own
    upmix lowers them by 3 dB); sources with more channels than asked for
    are downmixed by ffmpeg.
    """
    path = Path(path)
    if not path.is_file():
        raise AudioError(f"no such file: {path}")

    def decode(extra: list[str]) -> tuple[int, np.ndarray]:
        args = ["-i", str(path), "-vn", "-f", "wav", "-acodec", "pcm_f32le", *extra, "-ar", str(sr), "-"]
        try:
            return _parse_wav(runner(args))
        except AudioError as exc:
            raise AudioError(str(exc), "That file doesn't look like audio we can read.") from exc

    native, data = decode([])
    if native != channels and native != 1:
        native, data = decode(["-ac", str(channels)])
    usable = data.size - data.size % native
    if usable == 0:
        raise AudioError(f"no audio found in {path.name}", "That file has no audio in it.")
    samples = data[:usable].reshape(-1, native)
    if native != channels:  # mono source
        samples = np.repeat(samples, channels, axis=1)
    return AudioClip(samples.copy(), sr)


def save_audio(
    clip: AudioClip,
    path: str | Path,
    bitrate: str = MP3_BITRATE,
    tags: dict[str, str] | None = None,
    runner: FfmpegRunner = run_ffmpeg,
) -> Path:
    """Encode ``clip``; the format comes from the extension (.wav, .mp3, ...)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.ascontiguousarray(np.clip(clip.samples, -1.0, 1.0), dtype=np.float32)
    args = ["-y", "-f", "f32le", "-ar", str(clip.sr), "-ac", str(clip.channels), "-i", "-"]
    if path.suffix.lower() == ".mp3":
        args += ["-codec:a", "libmp3lame", "-b:a", bitrate]
    for key, value in (tags or {}).items():
        args += ["-metadata", f"{key}={value}"]
    args.append(str(path))
    runner(args, stdin=samples.tobytes())
    return path
