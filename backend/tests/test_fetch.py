from pathlib import Path

import numpy as np
import pytest

from lyrix.config import Settings
from lyrix.domain.errors import AudioError, FetchError
from lyrix.domain.values import AudioClip
from lyrix.engines.youtube import VideoInfo, YtDlpDownloader, friendly_message, is_youtube_url
from lyrix.stages.fetch import SONG_FILE, FetchStage, UploadSource, YouTubeSource

URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def settings(tmp_path, **kw):
    return Settings(data_dir=tmp_path, max_song_seconds=kw.get("secs", 300), max_upload_mb=kw.get("mb", 1))


class FakeDownloader:
    def __init__(self, info=VideoInfo("Naa Song", 200.0)):
        self.info, self.downloads = info, []

    def probe(self, url):
        return self.info

    def download(self, url, dest_dir):
        self.downloads.append(url)
        path = dest_dir / "source.webm"
        path.write_bytes(b"webm")
        return path


def fake_loader(seconds=10.0, error=None):
    def load(path: Path):
        if error:
            raise error
        return AudioClip(np.zeros((int(seconds * 100), 2)), 100)
    return load


def fake_saver(clip, path):
    path.write_bytes(b"wav")
    return path


def stage(tmp_path, downloader=None, loader=None, **kw):
    return FetchStage(settings(tmp_path, **kw), downloader, loader or fake_loader(), fake_saver)


def test_upload_is_saved_decoded_and_reported(tmp_path):
    progress = []
    result = stage(tmp_path).fetch(UploadSource("my_song.MP3", b"abc"), tmp_path / "job", progress.append)
    assert result.source_path == tmp_path / "job" / "source.mp3"
    assert result.source_path.read_bytes() == b"abc"
    assert result.song_path == tmp_path / "job" / SONG_FILE
    assert result.title == "my song" and result.source_kind == "upload"
    assert result.duration == 10.0
    assert progress[0] == 0 and progress[-1] == 100 and progress == sorted(progress)


@pytest.mark.parametrize(
    "source, message",
    [
        (UploadSource("notes.txt", b"abc"), "Please upload an audio file"),
        (UploadSource("noext", b"abc"), "Please upload an audio file"),
        (UploadSource("a.wav", b""), "That file is empty."),
        (UploadSource("a.wav", b"x" * (1024 * 1024 + 1)), "The limit is 1 MB."),
    ],
)
def test_bad_uploads_are_rejected_before_writing(tmp_path, source, message):
    with pytest.raises(FetchError) as err:
        stage(tmp_path).fetch(source, tmp_path / "job")
    assert message in err.value.user_message
    assert not list((tmp_path / "job").glob("source.*"))


def test_upload_filename_cannot_escape_job_folder(tmp_path):
    result = stage(tmp_path).fetch(UploadSource("../../evil.wav", b"abc"), tmp_path / "job")
    assert result.source_path.parent == tmp_path / "job"


def test_too_long_song_is_rejected_after_decode(tmp_path):
    with pytest.raises(FetchError) as err:
        stage(tmp_path, loader=fake_loader(301), secs=300).fetch(UploadSource("a.wav", b"x"), tmp_path)
    assert err.value.user_message == "That song is 5:01 long. Songs can be up to 5:00."


def test_too_short_and_undecodable_files(tmp_path):
    with pytest.raises(FetchError, match="0.50s"):
        stage(tmp_path, loader=fake_loader(0.5)).fetch(UploadSource("a.wav", b"x"), tmp_path)
    bad = fake_loader(error=AudioError("ffmpeg failed", "That file doesn't look like audio we can read."))
    with pytest.raises(FetchError) as err:
        stage(tmp_path, loader=bad).fetch(UploadSource("a.mp3", b"x"), tmp_path)
    assert err.value.user_message == "That file doesn't look like audio we can read."


def test_youtube_download(tmp_path):
    dl = FakeDownloader()
    result = stage(tmp_path, dl).fetch(YouTubeSource(URL), tmp_path / "job")
    assert dl.downloads == [URL]
    assert result.title == "Naa Song" and result.source_kind == "youtube"
    assert result.source_path.name == "source.webm"


def test_youtube_length_checked_before_download(tmp_path):
    dl = FakeDownloader(VideoInfo("Long", 601.0))
    with pytest.raises(FetchError, match="601"):
        stage(tmp_path, dl).fetch(YouTubeSource(URL), tmp_path)
    assert dl.downloads == []


def test_youtube_rejects_live_bad_links_and_missing_downloader(tmp_path):
    with pytest.raises(FetchError) as live:
        stage(tmp_path, FakeDownloader(VideoInfo("Live", None, is_live=True))).fetch(YouTubeSource(URL), tmp_path)
    assert "Live streams" in live.value.user_message
    with pytest.raises(FetchError) as bad:
        stage(tmp_path, FakeDownloader()).fetch(YouTubeSource("https://example.com/v=abc"), tmp_path)
    assert "YouTube video link" in bad.value.user_message
    with pytest.raises(FetchError) as none:
        stage(tmp_path).fetch(YouTubeSource(URL), tmp_path)
    assert "aren't available" in none.value.user_message


def test_youtube_unknown_length_still_checked_after_decode(tmp_path):
    dl = FakeDownloader(VideoInfo("?", None))
    with pytest.raises(FetchError, match="400"):
        stage(tmp_path, dl, loader=fake_loader(400)).fetch(YouTubeSource(URL), tmp_path)


@pytest.mark.parametrize(
    "url, ok",
    [
        (URL, True),
        ("youtu.be/dQw4w9WgXcQ", True),
        ("https://m.youtube.com/watch?feature=share&v=dQw4w9WgXcQ", True),
        ("https://music.youtube.com/watch?v=dQw4w9WgXcQ", True),
        ("https://youtube.com/shorts/abcdefgh", True),
        ("https://vimeo.com/123456", False),
        ("https://youtube.com/channel/xyz", False),
        ("not a url", False),
    ],
)
def test_is_youtube_url(url, ok):
    assert is_youtube_url(url) is ok


def test_friendly_messages():
    assert friendly_message("ERROR: [youtube] x: Private video. Sign in") == "This YouTube video is private."
    assert "age-restricted" in friendly_message("Sign in to confirm your age")
    assert friendly_message("ERROR: Video unavailable") == "This YouTube video is unavailable."
    assert friendly_message("weird") == "Couldn't download that YouTube video."


# --- YtDlpDownloader against a fake yt_dlp module (no network) -------------


class FakeYDL:
    info = {"title": "Song", "duration": 180, "is_live": False}
    error = None
    seen = []

    def __init__(self, opts):
        self.opts = opts

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, url, download):
        FakeYDL.seen.append((self.opts, download))
        if FakeYDL.error:
            raise FakeYDL.error
        if download:
            Path(self.opts["outtmpl"].replace("%(ext)s", "m4a")).write_bytes(b"m4a")
        return FakeYDL.info


class FakeYtDlp:
    YoutubeDL = FakeYDL


@pytest.fixture
def ydl():
    FakeYDL.info = {"title": "Song", "duration": 180, "is_live": False}
    FakeYDL.error = None
    FakeYDL.seen = []
    return YtDlpDownloader(FakeYtDlp)


def test_ytdlp_probe_and_download(ydl, tmp_path):
    info = ydl.probe(URL)
    assert info == VideoInfo("Song", 180.0, False)
    path = ydl.download(URL, tmp_path / "job")
    assert path.name == "source.m4a"
    opts, download = FakeYDL.seen[-1]
    assert download and opts["noplaylist"] and opts["format"] == "bestaudio/best"


def test_ytdlp_errors_become_fetch_errors(ydl, tmp_path):
    FakeYDL.error = RuntimeError("ERROR: [youtube] abc: Private video")
    with pytest.raises(FetchError) as err:
        ydl.probe(URL)
    assert err.value.user_message == "This YouTube video is private."
    FakeYDL.error = None
    FakeYDL.info = {"_type": "playlist", "title": "Mix"}
    with pytest.raises(FetchError, match="playlist"):
        ydl.probe(URL)


def test_ytdlp_missing_module_is_friendly(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_ytdlp(name, *a, **kw):
        if name == "yt_dlp":
            raise ImportError(name)
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_ytdlp)
    with pytest.raises(FetchError) as err:
        YtDlpDownloader().probe(URL)
    assert "aren't available" in err.value.user_message
