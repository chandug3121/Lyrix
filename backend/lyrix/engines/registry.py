"""One place that owns the heavy models for the whole process.

``ModelRegistry`` builds the Demucs separator, the Seed-VC converter and
the WhisperX word timer (unless ``LYRIX_WORD_TIMING=false``) from ``Settings`` the first time they are asked for, and ``warm_up()``
loads their weights onto the GPU at startup so the first user doesn't
wait for it. The GPU worker runs one job at a time, so the models are
shared by every job without locking.

Nothing heavy is imported here; the engines import torch and friends
lazily when they load. Tests pass their own factories.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

from ..config import Settings, get_settings
from ..domain.errors import LyrixError
from .converter import SeedVcConverter, SeedVcOptions, VoiceConverter
from .separator import DemucsSeparator, FallbackSeparator, Separator, default_separator
from .words import WhisperXTimer, WordTimer

log = logging.getLogger(__name__)

SeparatorFactory = Callable[[Settings], Separator]
ConverterFactory = Callable[[Settings], VoiceConverter]
WordTimerFactory = Callable[[Settings], "WordTimer | None"]


def build_separator(settings: Settings) -> Separator:
    return default_separator(
        settings.device,
        model_name=settings.demucs_model,
        shifts=settings.demucs_shifts,
        overlap=settings.demucs_overlap,
        segment=settings.demucs_segment,
    )


def build_converter(settings: Settings) -> VoiceConverter:
    return SeedVcConverter(
        repo_dir=settings.seedvc_dir,
        mode=settings.seedvc_mode,
        device=settings.device,
        options=SeedVcOptions(steps=settings.seedvc_steps, cfg_rate=settings.seedvc_cfg_rate, fp16=settings.seedvc_fp16),
        python=settings.seedvc_python,
        timeout=float(settings.seedvc_timeout),
    )


def build_word_timer(settings: Settings) -> WordTimer | None:
    if not settings.word_timing:
        return None
    return WhisperXTimer(
        device=settings.device,
        model_name=settings.whisper_model,
        compute_type=settings.whisper_compute_type,
        batch_size=settings.whisper_batch_size,
        align_model=settings.whisper_align_model,
    )


@dataclass
class WarmUpReport:
    """What ``warm_up`` managed to load; ``ok`` is False if anything failed."""

    loaded: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failed


class ModelRegistry:
    def __init__(
        self,
        settings: Settings,
        separator_factory: SeparatorFactory = build_separator,
        converter_factory: ConverterFactory = build_converter,
        word_timer_factory: WordTimerFactory = build_word_timer,
    ) -> None:
        self.settings = settings
        self._separator_factory = separator_factory
        self._converter_factory = converter_factory
        self._word_timer_factory = word_timer_factory
        self._word_timer: WordTimer | None = None
        self._word_timer_built = False
        self._separator: Separator | None = None
        self._converter: VoiceConverter | None = None
        self._lock = threading.Lock()

    @property
    def separator(self) -> Separator:
        with self._lock:
            if self._separator is None:
                self._separator = self._separator_factory(self.settings)
            return self._separator

    @property
    def converter(self) -> VoiceConverter:
        with self._lock:
            if self._converter is None:
                self._converter = self._converter_factory(self.settings)
            return self._converter

    @property
    def word_timer(self) -> WordTimer | None:
        """None when word timing is turned off."""
        with self._lock:
            if not self._word_timer_built:
                self._word_timer = self._word_timer_factory(self.settings)
                self._word_timer_built = True
            return self._word_timer

    def warm_up(self) -> WarmUpReport:
        """Load model weights now. Never raises: a model that fails to load is
        logged and reported, and the job that needs it fails with a friendly
        message later (Demucs failures still fall back to centre-cancel)."""
        report = WarmUpReport()
        sep = self.separator
        demucs = sep.primary if isinstance(sep, FallbackSeparator) else sep
        targets: list[tuple[str, object]] = [("separator", demucs), ("converter", self.converter)]
        timer = self.word_timer
        if timer is not None:
            targets.append(("word timer", timer))
        for label, engine in targets:
            load = getattr(engine, "load", None)
            if load is None:
                report.loaded.append(label)
                continue
            if isinstance(engine, DemucsSeparator) and not engine.available():
                report.failed[label] = "demucs is not installed"
                log.warning("demucs not installed; separation will use centre-cancel")
                continue
            if isinstance(engine, WhisperXTimer) and not engine.available():
                report.failed[label] = "whisperx is not installed"
                log.warning("whisperx not installed; phrases will come from loudness only")
                continue
            try:
                load()
            except LyrixError as exc:
                report.failed[label] = str(exc)
                log.warning("%s failed to load: %s", label, exc)
            except Exception as exc:  # e.g. a download error from torch hub
                report.failed[label] = str(exc)
                log.exception("%s failed to load", label)
            else:
                report.loaded.append(label)
        return report


@lru_cache
def get_registry() -> ModelRegistry:
    """The process-wide registry, built from the environment settings."""
    return ModelRegistry(get_settings())
