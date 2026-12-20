"""Telugu text to speech for the guide vocal.

The TTS voice is never heard in the final song: it only gives the guide
vocal clear Telugu words, which the retuner then puts on the singer's
tune and Seed-VC turns into the singer's voice.

* ``TtsEngine`` is the interface: ``speak(text, voice) -> AudioClip`` (mono).
* ``EdgeTts`` uses Microsoft's neural Telugu voices through ``edge-tts``
  (online, best pronunciation). Male and female voices.
* ``MmsTts`` uses Meta's MMS-TTS Telugu model through ``transformers``
  (offline, one voice; the retuner replaces its pitch anyway).
* ``FallbackTts`` tries one engine and drops to the other on ``TtsError``.

Every heavy or network library is imported lazily inside the engine and
can be swapped for a fake in tests.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import tempfile
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..audio import load_audio, rms
from ..domain.errors import TtsError
from ..domain.values import AudioClip, GuideVoice

log = logging.getLogger(__name__)

TTS_SR = 24000  # edge-tts streams 24 kHz audio

EDGE_VOICES = {
    GuideVoice.FEMALE: "te-IN-ShrutiNeural",
    GuideVoice.MALE: "te-IN-MohanNeural",
}
MMS_MODEL = "facebook/mms-tts-tel"

AudioLoader = Callable[[Path, int], AudioClip]


def _default_loader(path: Path, sr: int) -> AudioClip:
    return load_audio(path, sr=sr, channels=1)


def _check_text(text: str) -> str:
    text = " ".join(text.split())
    if not text:
        raise TtsError("empty line", "A lyric line is empty.")
    return text


def _check_speech(clip: AudioClip, engine: str) -> AudioClip:
    if clip.frames == 0 or rms(clip.samples) < 1e-4:
        raise TtsError(f"{engine} returned silence")
    return clip.mono()


class TtsEngine(ABC):
    """``speak`` may be called from several threads at once (the guide stage
    speaks lines in parallel), so engines must be thread-safe."""

    name: str = "tts"

    @abstractmethod
    def speak(self, text: str, voice: GuideVoice) -> AudioClip:
        """Say ``text`` in Telugu; mono clip. Raise ``TtsError`` on failure."""


def _run_coroutine(factory: Callable[[], Any]) -> None:
    """Run an async job from sync code, even when an event loop is running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(factory())
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(lambda: asyncio.run(factory())).result()


class EdgeTts(TtsEngine):
    """Microsoft Edge neural voices (needs internet)."""

    name = "edge"

    def __init__(
        self,
        voices: dict[GuideVoice, str] | None = None,
        retries: int = 2,
        loader: AudioLoader | None = None,
        edge_tts_module: Any = None,
    ) -> None:
        self.voices = voices or dict(EDGE_VOICES)
        self.retries = max(1, retries)
        self.loader = loader or _default_loader
        self._edge_tts = edge_tts_module

    def _module(self) -> Any:
        if self._edge_tts is None:
            try:
                import edge_tts
            except ImportError as exc:
                raise TtsError("edge-tts is not installed") from exc
            self._edge_tts = edge_tts
        return self._edge_tts

    def speak(self, text: str, voice: GuideVoice) -> AudioClip:
        text = _check_text(text)
        module = self._module()
        voice_name = self.voices[GuideVoice(voice)]
        last: Exception | None = None
        with tempfile.TemporaryDirectory(prefix="lyrix-tts-") as tmp:
            out = Path(tmp) / "line.mp3"
            for attempt in range(1, self.retries + 1):
                try:
                    _run_coroutine(lambda: module.Communicate(text, voice_name).save(str(out)))
                    if not out.is_file() or out.stat().st_size == 0:
                        raise TtsError("edge-tts wrote no audio")
                    return _check_speech(self.loader(out, TTS_SR), self.name)
                except Exception as exc:  # network and service errors vary
                    last = exc
                    log.warning("edge-tts attempt %d/%d failed: %s", attempt, self.retries, exc)
        raise TtsError(f"edge-tts failed: {last}") from last


class MmsTts(TtsEngine):
    """Meta MMS-TTS Telugu (offline). The model is loaded once and kept."""

    name = "mms"

    def __init__(self, device: str = "cpu", model_name: str = MMS_MODEL) -> None:
        self.device = device
        self.model_name = model_name
        self._model: Any = None
        self._tokenizer: Any = None
        self._lock = threading.Lock()  # one load, and one synthesis at a time on the model

    # -- model plumbing (swapped out in tests) -------------------------

    def load(self) -> tuple[Any, Any]:
        with self._lock:
            return self._load()

    def _load(self) -> tuple[Any, Any]:
        if self._model is None:
            try:
                from transformers import AutoTokenizer, VitsModel
            except ImportError as exc:
                raise TtsError("transformers is not installed") from exc
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._model = VitsModel.from_pretrained(self.model_name).to(self.device).eval()
            except Exception as exc:
                raise TtsError(f"could not load {self.model_name}: {exc}") from exc
        return self._model, self._tokenizer

    def _romanize(self, text: str) -> str:
        try:
            import uroman
        except ImportError as exc:
            raise TtsError("this MMS model needs the uroman package") from exc
        return str(uroman.Uroman().romanize_string(text))

    def _synthesize(self, model: Any, tokenizer: Any, text: str) -> tuple[np.ndarray, int]:
        import torch

        inputs = tokenizer(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            wave = model(**inputs).waveform
        return wave[0].cpu().numpy(), int(model.config.sampling_rate)

    # -- interface -----------------------------------------------------

    def speak(self, text: str, voice: GuideVoice) -> AudioClip:
        text = _check_text(text)
        model, tokenizer = self.load()
        if getattr(tokenizer, "is_uroman", False):
            text = self._romanize(text)
        try:
            with self._lock:
                wave, sr = self._synthesize(model, tokenizer, text)
        except TtsError:
            raise
        except Exception as exc:
            raise TtsError(f"mms-tts failed: {exc}") from exc
        return _check_speech(AudioClip(np.asarray(wave, dtype=np.float32).reshape(-1), sr), self.name)


class FallbackTts(TtsEngine):
    """Use ``primary``; on ``TtsError`` use ``fallback`` for that line."""

    def __init__(self, primary: TtsEngine, fallback: TtsEngine) -> None:
        self.primary = primary
        self.fallback = fallback
        self.last_used: str | None = None

    @property
    def name(self) -> str:  # type: ignore[override]
        return self.last_used or self.primary.name

    def speak(self, text: str, voice: GuideVoice) -> AudioClip:
        text = _check_text(text)  # an empty line is the user's, not the engine's, fault
        try:
            clip = self.primary.speak(text, voice)
            self.last_used = self.primary.name
            return clip
        except TtsError as exc:
            log.warning("%s failed (%s); falling back to %s", self.primary.name, exc, self.fallback.name)
        try:
            clip = self.fallback.speak(text, voice)
        except TtsError as exc:
            raise TtsError(f"all TTS engines failed: {exc}") from exc
        self.last_used = self.fallback.name
        return clip


def default_tts(engine: str = "edge", device: str = "cpu") -> TtsEngine:
    """The configured engine first (``LYRIX_TTS_ENGINE``), the other as fallback."""
    edge, mms = EdgeTts(), MmsTts(device)
    return FallbackTts(edge, mms) if engine == "edge" else FallbackTts(mms, edge)
