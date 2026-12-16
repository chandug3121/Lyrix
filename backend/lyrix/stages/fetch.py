"""Fetch stage: get the song from an upload or a YouTube link.

Checks, in order, so the cheap ones fail fast:

* uploads: file type (by extension), not empty, at most ``max_upload_mb``;
* YouTube: a real video link, not live, at most ``max_song_seconds`` long
  (checked before downloading when YouTube reports the length);
* both: ffmpeg must find audio in it, and the decoded song must be at
  most ``max_song_seconds`` long.

The result is written to the job folder as ``source.<ext>`` (as received)
and ``song.wav`` (44.1 kHz stereo), which later stages read.

In a pipeline, ``run(ctx)`` reads the source from the job's ``source``
param; ``fetch(source, workdir, report)`` does the work.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Union

from ..audio import load_audio
from ..config import Settings
from ..domain.errors import AudioError, FetchError
from ..domain.models import StageName
from ..domain.values import AudioClip
from ..engines.youtube import YouTubeDownloader, is_youtube_url
from ..jobs.pipeline import JobContext, Stage

ALLOWED_EXTENSIONS = frozenset(
    {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".oga", ".flac", ".opus", ".webm", ".mp4", ".mkv", ".wma"}
)
SONG_FILE = "song.wav"

Report = Callable[[float], None]
AudioLoader = Callable[[Path], AudioClip]
AudioSaver = Callable[[AudioClip, Path], Path]


@dataclass(frozen=True)
class UploadSource:
    filename: str
    data: bytes

    kind: Literal["upload"] = "upload"


@dataclass(frozen=True)
class YouTubeSource:
    url: str

    kind: Literal["youtube"] = "youtube"


SongSource = Union[UploadSource, YouTubeSource]


@dataclass(frozen=True)
class FetchedSong:
    clip: AudioClip
    title: str
    source_kind: str
    source_path: Path  # the file as received
    song_path: Path  # decoded 44.1 kHz stereo WAV

    @property
    def duration(self) -> float:
        return self.clip.duration


def _title_from_filename(filename: str) -> str:
    stem = Path(filename).stem.replace("_", " ").strip()
    return stem or "Uploaded song"


def _fmt_minutes(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}:{s:02d}"


class FetchStage(Stage):
    name = StageName.FETCH
    weight = 0.1

    def __init__(
        self,
        settings: Settings,
        downloader: YouTubeDownloader | None = None,
        loader: AudioLoader = load_audio,
        saver: AudioSaver | None = None,
    ) -> None:
        self.settings = settings
        self.downloader = downloader
        self.loader = loader
        self.saver = saver or (lambda clip, path: clip.save(path))

    def run(self, ctx: JobContext) -> FetchedSong:
        source = ctx.param("source")
        if not isinstance(source, (UploadSource, YouTubeSource)):
            raise FetchError(f"job {ctx.job.id} has no song source", "Please upload the song again.")
        song = self.fetch(source, ctx.workdir, ctx.reporter(self.name))
        ctx.keep(song.song_path, song.clip)
        ctx.meta.update(title=song.title, duration=round(song.duration, 2), source_kind=song.source_kind)
        return song

    def fetch(self, source: SongSource, workdir: Path, report: Report | None = None) -> FetchedSong:
        report = report or (lambda pct: None)
        workdir.mkdir(parents=True, exist_ok=True)
        report(0)
        if isinstance(source, UploadSource):
            path, title = self._save_upload(source, workdir)
        elif isinstance(source, YouTubeSource):
            path, title = self._download(source, workdir, report)
        else:  # pragma: no cover - guarded by the type
            raise FetchError(f"unknown source {source!r}")
        report(70)

        clip = self._decode(path)
        self._check_length(clip.duration)
        report(90)
        song_path = self.saver(clip, workdir / SONG_FILE)
        report(100)
        return FetchedSong(clip, title, source.kind, path, song_path)

    # -- uploads ---------------------------------------------------------

    def _save_upload(self, source: UploadSource, workdir: Path) -> tuple[Path, str]:
        ext = Path(source.filename or "").suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            nice = ", ".join(sorted(e.lstrip(".") for e in ALLOWED_EXTENSIONS))
            raise FetchError(f"extension {ext or '(none)'!r} not allowed", f"Please upload an audio file ({nice}).")
        if not source.data:
            raise FetchError("empty upload", "That file is empty.")
        if len(source.data) > self.settings.max_upload_bytes:
            raise FetchError(
                f"upload is {len(source.data)} bytes",
                f"That file is too big. The limit is {self.settings.max_upload_mb} MB.",
            )
        path = workdir / f"source{ext}"
        path.write_bytes(source.data)
        return path, _title_from_filename(source.filename)

    # -- YouTube ---------------------------------------------------------

    def _download(self, source: YouTubeSource, workdir: Path, report: Report) -> tuple[Path, str]:
        if not is_youtube_url(source.url):
            raise FetchError(f"not a YouTube url: {source.url!r}", "That doesn't look like a YouTube video link.")
        if self.downloader is None:
            raise FetchError("no downloader configured", "YouTube links aren't available on this server.")
        info = self.downloader.probe(source.url)
        if info.is_live:
            raise FetchError("live stream", "Live streams can't be used. Please pick a regular video.")
        if info.duration is not None:
            self._check_length(info.duration)
        report(10)
        path = self.downloader.download(source.url, workdir)
        return path, info.title

    # -- shared ----------------------------------------------------------

    def _decode(self, path: Path) -> AudioClip:
        try:
            return self.loader(path)
        except AudioError as exc:
            raise FetchError(str(exc), exc.user_message) from exc

    def _check_length(self, seconds: float) -> None:
        limit = self.settings.max_song_seconds
        if seconds > limit:
            raise FetchError(
                f"song is {seconds:.1f}s, limit {limit}s",
                f"That song is {_fmt_minutes(seconds)} long. Songs can be up to {_fmt_minutes(limit)}.",
            )
        if seconds < 1.0:
            raise FetchError(f"song is {seconds:.2f}s", "That song is too short.")
