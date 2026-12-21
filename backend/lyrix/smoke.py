"""GPU smoke test: one real clip end to end, timed stage by stage.

Run it on the machine that will serve LyriX (Anushu's RTX 3060 laptop)
to check the 3-minute target before anything else:

    python scripts/smoke.py path/to/song.mp3            # first 30 s
    python scripts/smoke.py song.mp3 --clip 0           # the whole song
    python scripts/smoke.py song.mp3 --speed fast --out parody.mp3

``SmokeTest`` builds the same pipelines the server uses (or the ones it
is given), loads the models first (timed on its own, since the server
does that once at startup), then runs a song job and a parody job in a
scratch data folder. ``SmokeReport`` holds the time per stage and a
projection to a 4-minute song, which is what the design doc's budget is
for, and says which stage to tune when the projection misses the target.

Nothing heavy is imported here: the engines import torch and friends
when they load, and the GPU probe only looks at torch if an engine has
already imported it.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .audio import load_audio
from .config import Settings
from .domain.errors import LyrixError
from .domain.models import PARODY_STAGES, SONG_STAGES, StageName
from .domain.values import AudioClip
from .jobs.pipeline import Job, JobContext, JobKind, Pipeline
from .jobs.queue import folder_context_factory
from .stages.fetch import UploadSource

log = logging.getLogger(__name__)

TARGET_SECONDS = 180.0  # song preparation + one parody render
REFERENCE_SONG_SECONDS = 240.0  # the design doc budgets for a 4-minute song

# Upper ends of the design doc's estimates for a 4-minute song on an RTX 3060.
STAGE_BUDGET: dict[StageName, float] = {
    StageName.FETCH: 15.0,
    StageName.SEPARATE: 30.0,
    StageName.ANALYSE: 14.0,  # WORLD about 5 s, WhisperX word timing about 9 s
    StageName.ALIGN: 1.0,
    StageName.GUIDE: 25.0,
    StageName.CONVERT: 90.0,
    StageName.MIX: 5.0,
}

STAGE_TIPS: dict[StageName, str] = {
    StageName.FETCH: "Decoding is slow: make sure ffmpeg on PATH is a native build, not a wrapper script.",
    StageName.SEPARATE: (
        "Demucs is slow: check it runs on the GPU (LYRIX_DEVICE=cuda), keep LYRIX_DEMUCS_SHIFTS=0 "
        "and try LYRIX_DEMUCS_OVERLAP=0.1 (or LYRIX_SPEED=fast)."
    ),
    StageName.ANALYSE: (
        "WORLD pitch tracking runs on the CPU: plug the laptop in and use the high performance power plan. "
        "Word timing (WhisperX) is the other part: try LYRIX_WHISPER_MODEL=medium or small."
    ),
    StageName.ALIGN: "Alignment should take no time at all; please report this one.",
    StageName.GUIDE: (
        "The guide vocal is slow: raise LYRIX_TTS_WORKERS (edge-tts waits on the network), "
        "or set LYRIX_TTS_ENGINE=mms if the connection is poor."
    ),
    StageName.CONVERT: (
        "Seed-VC is slow: lower LYRIX_SEEDVC_STEPS (try 15, or LYRIX_SPEED=fast for 10), "
        "keep LYRIX_SEEDVC_MODE=inprocess and LYRIX_SEEDVC_FP16=true."
    ),
    StageName.MIX: "MP3 encoding is slow: make sure ffmpeg on PATH is a native build.",
}

# Four lines of placeholder Telugu lyrics for when none are given.
SAMPLE_LYRICS = "\n".join(
    [
        "ఈ రోజు మా ఇంట్లో పండగ సందడి",
        "అమ్మ చేసిన వంటకి అందరూ ఫిదా",
        "పాటలు పాడుతూ నవ్వులు పంచుతూ",
        "మన లిరిక్స్ తో కొత్త పాట వచ్చింది",
    ]
)

SONG_ID = "smoke-song"
PARODY_ID = "smoke-parody"


@dataclass(frozen=True)
class GpuInfo:
    name: str
    peak_gb: float


class GpuProbe:
    """GPU name and peak memory, read from torch only if it is already loaded."""

    @staticmethod
    def _torch() -> Any:
        torch = sys.modules.get("torch")
        if torch is None or not torch.cuda.is_available():
            return None
        return torch

    def reset(self) -> None:
        torch = self._torch()
        if torch is not None:
            torch.cuda.reset_peak_memory_stats()

    def read(self) -> GpuInfo | None:
        torch = self._torch()
        if torch is None:
            return None
        return GpuInfo(torch.cuda.get_device_name(0), round(torch.cuda.max_memory_allocated() / 1024**3, 2))


@dataclass
class SmokeReport:
    clip_seconds: float
    timings: dict[str, float] = field(default_factory=dict)  # stage name -> seconds
    model_load_seconds: float = 0.0
    engines: dict[str, Any] = field(default_factory=dict)  # separator, converter, guide voice, settings used
    gpu: GpuInfo | None = None
    output_path: str | None = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)

    # -- totals ------------------------------------------------------------

    def _sum(self, stages: Sequence[StageName]) -> float:
        return round(sum(self.timings.get(s.value, 0.0) for s in stages), 3)

    @property
    def song_seconds(self) -> float:
        return self._sum(SONG_STAGES)

    @property
    def parody_seconds(self) -> float:
        return self._sum(PARODY_STAGES)

    @property
    def total_seconds(self) -> float:
        """Song preparation plus one render; model loading is not counted
        because the server does it once at startup."""
        return round(self.song_seconds + self.parody_seconds, 3)

    @property
    def scale(self) -> float:
        return REFERENCE_SONG_SECONDS / self.clip_seconds if self.clip_seconds > 0 else 0.0

    def projected(self, stage: StageName) -> float:
        """Rough time for a 4-minute song: every stage grows about linearly
        with the song's length (Demucs chunks, Seed-VC converts sung lines)."""
        return round(self.timings.get(stage.value, 0.0) * self.scale, 1)

    @property
    def projected_seconds(self) -> float:
        return round(self.total_seconds * self.scale, 1)

    @property
    def passed(self) -> bool:
        return self.error is None and bool(self.timings) and self.projected_seconds <= TARGET_SECONDS

    @property
    def slow_stages(self) -> list[StageName]:
        """Stages over their design budget, slowest overrun first."""
        over = [s for s in STAGE_BUDGET if s.value in self.timings and self.projected(s) > STAGE_BUDGET[s]]
        return sorted(over, key=lambda s: self.projected(s) - STAGE_BUDGET[s], reverse=True)

    @property
    def tips(self) -> list[str]:
        return [STAGE_TIPS[s] for s in self.slow_stages]

    # -- output ------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "error": self.error,
            "clip_seconds": round(self.clip_seconds, 2),
            "timings": dict(self.timings),
            "projected_4min": {s.value: self.projected(s) for s in STAGE_BUDGET if s.value in self.timings},
            "song_seconds": self.song_seconds,
            "parody_seconds": self.parody_seconds,
            "total_seconds": self.total_seconds,
            "projected_seconds": self.projected_seconds,
            "target_seconds": TARGET_SECONDS,
            "model_load_seconds": round(self.model_load_seconds, 2),
            "engines": dict(self.engines),
            "gpu": None if self.gpu is None else {"name": self.gpu.name, "peak_gb": self.gpu.peak_gb},
            "output_path": self.output_path,
            "warnings": list(self.warnings),
            "tips": self.tips,
        }

    def format(self) -> str:
        lines = [f"LyriX smoke test on a {self.clip_seconds:.1f} s clip"]
        if self.gpu is not None:
            lines.append(f"GPU: {self.gpu.name}, peak memory {self.gpu.peak_gb:.2f} GB")
        if self.engines:
            lines.append("Engines: " + ", ".join(f"{k}={v}" for k, v in self.engines.items()))
        lines.append(f"Model loading (once at server start): {self.model_load_seconds:.1f} s")
        lines.append("")
        lines.append(f"{'stage':<10}{'clip s':>9}{'4-min s':>10}{'budget':>9}")
        for stage in STAGE_BUDGET:
            if stage.value not in self.timings:
                continue
            flag = "  slow" if stage in self.slow_stages else ""
            lines.append(
                f"{stage.value:<10}{self.timings[stage.value]:>9.1f}{self.projected(stage):>10.1f}"
                f"{STAGE_BUDGET[stage]:>9.0f}{flag}"
            )
        lines.append(
            f"{'total':<10}{self.total_seconds:>9.1f}{self.projected_seconds:>10.1f}{TARGET_SECONDS:>9.0f}"
        )
        lines.append("")
        if self.error:
            lines.append(f"FAILED: {self.error}")
        elif self.passed:
            lines.append(f"PASS: a 4-minute song should take about {self.projected_seconds:.0f} s (target {TARGET_SECONDS:.0f} s).")
        else:
            lines.append(f"OVER BUDGET: a 4-minute song would take about {self.projected_seconds:.0f} s (target {TARGET_SECONDS:.0f} s).")
        lines += [f"Warning: {w}" for w in self.warnings]
        lines += [f"Tip: {t}" for t in self.tips]
        if self.output_path:
            lines.append(f"Parody MP3: {self.output_path}")
        return "\n".join(lines)


AudioLoader = Callable[[Path], AudioClip]
AudioSaver = Callable[[AudioClip, Path], Path]


class SmokeTest:
    """Runs a song job and a parody job back to back and times them.

    Pass ``pipelines`` (and no ``registry``) to time fakes in tests; by
    default the server's own pipelines are built from ``settings`` with a
    fresh ``ModelRegistry``, whose models are loaded before timing starts.
    """

    def __init__(
        self,
        settings: Settings,
        pipelines: Mapping[JobKind, Pipeline] | None = None,
        registry: Any = None,
        gpu_probe: GpuProbe | None = None,
        loader: AudioLoader | None = None,
        saver: AudioSaver | None = None,
        clock: Callable[[], float] = time.perf_counter,
        job_loader: AudioLoader | None = None,
    ) -> None:
        self.settings = settings
        self.pipelines = pipelines
        self.registry = registry
        self.gpu_probe = gpu_probe or GpuProbe()
        self.loader = loader or (lambda path: load_audio(path))
        self.saver = saver or (lambda clip, path: clip.save(path))
        self.clock = clock
        self.job_loader = job_loader  # how job contexts read audio files (tests keep them in memory)

    def _context(self, make: Callable[[Job], JobContext], job: Job) -> JobContext:
        ctx = make(job)
        if self.job_loader is not None:
            ctx.loader = self.job_loader
        ctx.workdir.mkdir(parents=True, exist_ok=True)
        return ctx

    def _source(self, song: Path, workdir: Path, clip_seconds: float | None, start: float) -> tuple[UploadSource, float | None]:
        if not clip_seconds:
            return UploadSource(song.name, song.read_bytes()), None
        try:
            full = self.loader(song)
        except LyrixError:
            raise
        except Exception as exc:
            raise LyrixError(f"could not read {song}: {exc}", "We couldn't read that song file.") from exc
        if start >= full.duration:
            raise LyrixError(f"start {start}s is past the end ({full.duration:.1f}s)", "The clip starts after the song ends.")
        clip = full.slice(start, min(full.duration, start + clip_seconds))
        path = self.saver(clip, workdir / "smoke-input.wav")
        return UploadSource(f"{song.stem}.wav", Path(path).read_bytes()), clip.duration

    def run(
        self,
        song: Path,
        lyrics: str | None = None,
        clip_seconds: float | None = 30.0,
        start: float = 0.0,
        workdir: Path | None = None,
    ) -> SmokeReport:
        """Time one song end to end in ``workdir``. With no ``workdir`` a
        temporary folder is used and deleted afterwards; pass a folder to
        keep the job files and the parody MP3."""
        song = Path(song)
        if not song.is_file():
            raise FileNotFoundError(song)
        if workdir is None:
            with tempfile.TemporaryDirectory(prefix="lyrix-smoke-") as tmp:
                report = self.run(song, lyrics, clip_seconds, start, Path(tmp))
                report.output_path = None  # deleted with the folder
                return report

        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        settings = self.settings.model_copy(update={"data_dir": workdir})
        report = SmokeReport(clip_seconds=float(clip_seconds or 0.0))
        report.engines.update(
            device=settings.device,
            speed=settings.speed,
            seedvc_steps=settings.seedvc_steps,
            demucs_shifts=settings.demucs_shifts,
            demucs_overlap=settings.demucs_overlap,
            tts=settings.tts_engine,
            word_timing=settings.whisper_model if settings.word_timing else "off",
        )

        pipelines = self.pipelines
        registry = self.registry
        if pipelines is None:
            from .engines.registry import ModelRegistry
            from .main import build_pipelines

            registry = registry or ModelRegistry(settings)
            pipelines = build_pipelines(settings, registry)
        if registry is not None:
            started = self.clock()
            warm = registry.warm_up()
            report.model_load_seconds = round(self.clock() - started, 3)
            for label, why in warm.failed.items():
                report.warnings.append(f"{label} did not load: {why}")

        make_context = folder_context_factory(settings)
        ctx: JobContext | None = None
        try:
            source, trimmed = self._source(song, workdir, clip_seconds, start)
            if trimmed is not None:
                report.clip_seconds = trimmed
            self.gpu_probe.reset()

            song_job = Job(JobKind.SONG, SONG_ID, {"source": source})
            ctx = self._context(make_context, song_job)
            pipelines[JobKind.SONG].run(ctx)
            report.timings.update(ctx.timings)
            song_meta = dict(ctx.meta)
            ctx.forget_clips()
            if song_meta.get("duration"):
                report.clip_seconds = float(song_meta["duration"])

            parody_job = Job(
                JobKind.PARODY,
                PARODY_ID,
                {
                    "song_id": SONG_ID,
                    "lyrics": lyrics or SAMPLE_LYRICS,
                    "pitch_shift": 0,
                    "vocal_gain_db": 0.0,
                    "title": f"{song_meta.get('title') or song.stem} (smoke test)",
                },
            )
            ctx = self._context(make_context, parody_job)
            pipelines[JobKind.PARODY].run(ctx)
            report.timings.update(ctx.timings)
            meta = {**song_meta, **ctx.meta}
            ctx.forget_clips()
        except LyrixError as exc:
            stage = ctx.stage.value if ctx is not None and ctx.stage is not None else "setup"
            report.error = f"{stage}: {exc.user_message} ({exc})"
            if ctx is not None:
                report.timings.update(ctx.timings)
            log.warning("smoke test failed at %s: %s", stage, exc)
            return report
        finally:
            report.gpu = self.gpu_probe.read()

        for key in ("separator", "converter", "guide_voice", "phrase_count", "converted_seconds"):
            if key in meta:
                report.engines[key] = meta[key]
        report.output_path = meta.get("output_path")
        if meta.get("separator") == "centre-cancel":
            report.warnings.append("Demucs did not run (centre-cancel fallback), so separation time isn't representative.")
        if settings.device == "cuda" and report.gpu is None:
            report.warnings.append("CUDA isn't available to torch: the models ran on the CPU or didn't load.")
        return report


# -- command line ------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="smoke.py",
        description="Time LyriX end to end on one real song clip and check the 3-minute target.",
    )
    p.add_argument("song", type=Path, help="a Telugu song file (mp3, wav, m4a, ...)")
    p.add_argument("--lyrics", type=Path, help="UTF-8 text file with parody lyrics (default: four sample lines)")
    p.add_argument("--clip", type=float, default=30.0, help="seconds of the song to use; 0 for the whole song (default 30)")
    p.add_argument("--start", type=float, default=0.0, help="where the clip starts, in seconds (default 0)")
    p.add_argument("--speed", choices=["fast", "balanced", "quality"], help="speed profile (default: LYRIX_SPEED or balanced)")
    p.add_argument("--steps", type=int, help="Seed-VC diffusion steps (overrides the profile)")
    p.add_argument("--device", choices=["cuda", "cpu"], help="default: LYRIX_DEVICE or cuda")
    p.add_argument("--keep", type=Path, help="keep the job files in this folder instead of a temporary one")
    p.add_argument("--out", type=Path, help="copy the parody MP3 here")
    p.add_argument("--json", type=Path, help="also write the report as JSON here")
    return p.parse_args(argv)


def settings_from_args(args: argparse.Namespace) -> Settings:
    """Environment settings, with the flags that were given on top."""
    overrides: dict[str, Any] = {}
    if args.speed:
        overrides["speed"] = args.speed
    if args.steps:
        overrides["seedvc_steps"] = args.steps
    if args.device:
        overrides["device"] = args.device
    return Settings(**overrides)


def main(argv: Sequence[str] | None = None, smoke: SmokeTest | None = None) -> int:
    """Exit code 0 when the target is met, 1 when over budget, 2 on failure."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not args.song.is_file():
        print(f"Song not found: {args.song}", file=sys.stderr)
        return 2
    lyrics = None
    if args.lyrics:
        try:
            lyrics = args.lyrics.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            print(f"Could not read lyrics from {args.lyrics}: {exc}", file=sys.stderr)
            return 2
    smoke = smoke or SmokeTest(settings_from_args(args))

    keep = args.keep or (Path(tempfile.mkdtemp(prefix="lyrix-smoke-")) if args.out else None)
    try:
        report = smoke.run(args.song, lyrics, clip_seconds=args.clip or None, start=args.start, workdir=keep)
        if args.out and report.output_path and Path(report.output_path).is_file():
            args.out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(report.output_path, args.out)
            report.output_path = str(args.out)
    finally:
        if keep is not None and args.keep is None:
            shutil.rmtree(keep, ignore_errors=True)

    print(report.format())
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    if report.error:
        return 2
    return 0 if report.passed else 1
