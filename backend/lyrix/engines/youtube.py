"""YouTube audio download.

``YouTubeDownloader`` is the interface the fetch stage uses; tests use a
fake. ``YtDlpDownloader`` is the real one and imports yt-dlp lazily.

Downloading from YouTube can break YouTube's Terms of Service and songs
are usually copyrighted, so this is meant for personal parody use.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ..domain.errors import FetchError

_YOUTUBE_URL = re.compile(
    r"^(https?://)?(www\.|m\.|music\.)?"
    r"(youtube\.com/(watch\?(.*&)?v=|shorts/|embed/|live/)|youtu\.be/)"
    r"[\w-]{6,}",
    re.IGNORECASE,
)


def is_youtube_url(url: str) -> bool:
    return bool(_YOUTUBE_URL.match(url.strip()))


@dataclass(frozen=True)
class VideoInfo:
    title: str
    duration: float | None  # seconds; None when YouTube doesn't say
    is_live: bool = False


class YouTubeDownloader(Protocol):
    def probe(self, url: str) -> VideoInfo:
        """Read title and length without downloading."""

    def download(self, url: str, dest_dir: Path) -> Path:
        """Download the best audio stream into ``dest_dir``; return its path."""


# yt-dlp error text -> what we tell the user.
_FRIENDLY = [
    (("private video",), "This YouTube video is private."),
    (("sign in to confirm your age", "age-restricted", "age restricted"), "This YouTube video is age-restricted, so it can't be downloaded."),
    (("not available in your country", "geo restrict", "geo-restrict"), "This YouTube video isn't available in this region."),
    (("members-only", "join this channel"), "This YouTube video is for channel members only."),
    (("copyright",), "This YouTube video was taken down."),
    (("video unavailable", "has been removed", "does not exist"), "This YouTube video is unavailable."),
    (("unable to download webpage", "timed out", "name resolution", "connection"), "Couldn't reach YouTube. Check the connection and try again."),
]


def friendly_message(detail: str) -> str:
    low = detail.lower()
    for needles, message in _FRIENDLY:
        if any(n in low for n in needles):
            return message
    return "Couldn't download that YouTube video."


class YtDlpDownloader:
    """Real downloader backed by yt-dlp (imported on first use)."""

    def __init__(self, yt_dlp_module: Any = None) -> None:
        self._yt_dlp = yt_dlp_module

    def _module(self) -> Any:
        if self._yt_dlp is None:
            try:
                import yt_dlp
            except ImportError as exc:
                raise FetchError("yt-dlp is not installed", "YouTube links aren't available on this server.") from exc
            self._yt_dlp = yt_dlp
        return self._yt_dlp

    def _options(self, **extra: Any) -> dict[str, Any]:
        opts: dict[str, Any] = {"noplaylist": True, "quiet": True, "no_warnings": True, "noprogress": True}
        opts.update(extra)
        return opts

    def probe(self, url: str) -> VideoInfo:
        info = self._extract(url, self._options(), download=False)
        return VideoInfo(
            title=str(info.get("title") or "YouTube song"),
            duration=float(info["duration"]) if info.get("duration") else None,
            is_live=bool(info.get("is_live")),
        )

    def download(self, url: str, dest_dir: Path) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        opts = self._options(format="bestaudio/best", outtmpl=str(dest_dir / "source.%(ext)s"))
        self._extract(url, opts, download=True)
        files = sorted(p for p in dest_dir.glob("source.*") if not p.name.endswith(".part"))
        if not files:
            raise FetchError("yt-dlp produced no file", "Couldn't download audio from that video.")
        return files[0]

    def _extract(self, url: str, opts: dict[str, Any], download: bool) -> dict[str, Any]:
        yt_dlp = self._module()
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url.strip(), download=download)
        except FetchError:
            raise
        except Exception as exc:  # yt-dlp raises many error types
            raise FetchError(f"yt-dlp: {exc}", friendly_message(str(exc))) from exc
        if not info:
            raise FetchError("yt-dlp returned no info", "Couldn't read that YouTube video.")
        if info.get("_type") == "playlist":
            raise FetchError("playlist link", "Please paste a link to a single video, not a playlist.")
        return info
