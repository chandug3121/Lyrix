"""REST API through FastAPI's test client, with fake pipelines (no GPU, no network).

The worker thread isn't started; each test runs queued jobs with
``svc.worker.run_once()`` so everything happens in order.
"""

import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from lyrix.config import Settings
from lyrix.domain.errors import AudioError, ConversionError, LyrixError
from lyrix.domain.models import PARODY_STAGES, JobStatus, SourceKind, StageName
from lyrix.engines.registry import WarmUpReport
from lyrix.jobs.pipeline import JobContext, JobKind, Pipeline, Stage
from lyrix.main import build_services, create_app
from lyrix.stages.fetch import UploadSource, YouTubeSource

YT = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


class FakeFetch(Stage):
    name = StageName.FETCH

    def __init__(self):
        self.sources = []

    def run(self, ctx: JobContext):
        src = ctx.param("source")
        self.sources.append(src)
        title = src.filename.rsplit(".", 1)[0] if isinstance(src, UploadSource) else "YouTube song"
        ctx.meta.update(title=title, duration=30.0)


class FakeSeparate(Stage):
    name = StageName.SEPARATE

    def run(self, ctx: JobContext):
        ctx.report(self.name, 50)
        (ctx.workdir / "instrumental.wav").write_bytes(b"RIFFwav")
        (ctx.workdir / "vocals.wav").write_bytes(b"RIFFvoice")


class FakeAnalyse(Stage):
    name = StageName.ANALYSE

    def run(self, ctx: JobContext):
        phrases = [{"start": 1.0, "end": 3.0}, {"start": 4.0, "end": 6.5}]
        (ctx.workdir / "phrases.json").write_text(json.dumps({"phrases": phrases}), encoding="utf-8")
        ctx.meta["phrase_count"] = len(phrases)


class FakeParodyStage(Stage):
    def __init__(self, name, fail=None):
        self.name = name
        self.fail = fail
        self.params = []

    def run(self, ctx: JobContext):
        self.params.append(dict(ctx.job.params))
        if self.fail is not None:
            raise self.fail
        if self.name is StageName.MIX:
            (ctx.workdir / "parody.mp3").write_bytes(b"ID3mp3")


def make_pipelines(fail_at=None, fail=None):
    stages = [FakeParodyStage(n, fail if n is fail_at else None) for n in PARODY_STAGES]
    return {
        JobKind.SONG: Pipeline("song", [FakeFetch(), FakeSeparate(), FakeAnalyse()]),
        JobKind.PARODY: Pipeline("parody", stages),
    }


@contextmanager
def make_client(tmp_path, pipelines=None, **settings):
    svc = build_services(Settings(data_dir=tmp_path, **settings), pipelines=pipelines or make_pipelines())
    encoded = []

    def fake_encode(src, dst):
        encoded.append(src.name)
        dst.write_bytes(b"ID3" + src.stem.encode())
        return dst

    svc.encode_mp3 = fake_encode
    svc.gpu_check = lambda: False
    svc.encoded = encoded
    with TestClient(create_app(svc, background=False)) as client:
        client.svc = svc
        yield client


@pytest.fixture
def client(tmp_path):
    with make_client(tmp_path) as c:
        yield c


def upload(client, name="naa_paata.mp3", data=b"ID3 song bytes"):
    return client.post("/api/songs", files={"file": (name, data, "audio/mpeg")})


def prepared_song(client):
    sid = upload(client).json()["song_id"]
    client.svc.worker.run_once()
    return sid


# -- songs ---------------------------------------------------------------


def test_upload_is_queued_then_prepared(client):
    r = upload(client)
    assert r.status_code == 202
    body = r.json()
    assert body["status"] == "queued" and body["queue_position"] == 0
    sid = body["song_id"]

    queued = client.get(f"/api/songs/{sid}").json()
    assert queued["status"] == "queued" and queued["phrases"] == [] and queued["queue_position"] == 0

    client.svc.worker.run_once()
    got = client.get(f"/api/songs/{sid}").json()
    assert got["status"] == "done" and got["progress"] == 100.0 and got["error"] is None
    assert got["title"] == "naa_paata" and got["duration"] == 30.0 and got["phrase_count"] == 2
    assert got["phrases"] == [{"index": 0, "start": 1.0, "end": 3.0}, {"index": 1, "start": 4.0, "end": 6.5}]
    assert got["queue_position"] is None

    song = client.svc.songs.get(sid)
    assert song.source_kind is SourceKind.UPLOAD and song.source_ref == "naa_paata.mp3"
    fetch = client.svc.worker.pipelines[JobKind.SONG].stages[0]
    assert fetch.sources == [UploadSource("naa_paata.mp3", b"ID3 song bytes")]


def test_youtube_link_is_queued(client):
    r = client.post("/api/songs", data={"youtube_url": YT})
    assert r.status_code == 202
    sid = r.json()["song_id"]
    assert client.svc.songs.get(sid).source_kind is SourceKind.YOUTUBE
    client.svc.worker.run_once()
    assert client.get(f"/api/songs/{sid}").json()["title"] == "YouTube song"
    fetch = client.svc.worker.pipelines[JobKind.SONG].stages[0]
    assert fetch.sources == [YouTubeSource(YT)]


def test_second_upload_waits_behind_the_first(client):
    first = upload(client).json()
    second = upload(client, "rendu.mp3").json()
    assert (first["queue_position"], second["queue_position"]) == (0, 1)


@pytest.mark.parametrize(
    "kwargs, code, message",
    [
        ({}, 400, "Please upload a song or paste a YouTube link (just one)."),
        (
            {"files": {"file": ("a.mp3", b"x", "audio/mpeg")}, "data": {"youtube_url": YT}},
            400,
            "Please upload a song or paste a YouTube link (just one).",
        ),
        ({"data": {"youtube_url": "https://example.com/song"}}, 400, "That doesn't look like a YouTube video link."),
        ({"files": {"file": ("notes.txt", b"x", "text/plain")}}, 415, "Please upload an audio file such as MP3, WAV or M4A."),
        ({"files": {"file": ("a.mp3", b"", "audio/mpeg")}}, 400, "That file is empty."),
    ],
)
def test_bad_song_requests_get_friendly_errors(client, kwargs, code, message):
    r = client.post("/api/songs", **kwargs)
    assert r.status_code == code
    assert r.json() == {"detail": message}
    assert len(client.svc.queue) == 0


def test_upload_over_the_size_limit_is_refused(tmp_path):
    with make_client(tmp_path, max_upload_mb=1) as c:
        r = upload(c, data=b"x" * (1024 * 1024 + 1))
        assert r.status_code == 413 and r.json()["detail"] == "That file is too big. The limit is 1 MB."
        assert len(c.svc.queue) == 0


def test_full_queue_fails_the_record_with_a_friendly_message(client):
    client.svc.queue.max_size = 0
    r = upload(client)
    assert r.status_code == 503
    assert r.json()["detail"] == "LyriX is very busy right now. Please try again in a few minutes."
    (song_id,) = client.svc.songs.all_ids()
    song = client.svc.songs.get(song_id)
    assert song.status is JobStatus.FAILED and song.error == r.json()["detail"]


def test_unknown_song_is_404(client):
    for path in ["/api/songs/" + "0" * 32, "/api/songs/../../etc", "/api/songs/" + "x" * 300]:
        r = client.get(path)
        assert r.status_code == 404, path
    assert client.get("/api/songs/" + "0" * 32).json()["detail"].startswith("We couldn't find that song")


def test_failed_song_shows_the_stage_and_user_message(tmp_path):
    class Silent(FakeAnalyse):
        def run(self, ctx):
            raise LyrixError("no vocals at all", "We couldn't hear any singing in this song.")

    pipes = make_pipelines()
    pipes[JobKind.SONG] = Pipeline("song", [FakeFetch(), FakeSeparate(), Silent()])
    with make_client(tmp_path, pipes) as c:
        sid = upload(c).json()["song_id"]
        c.svc.worker.run_once()
        got = c.get(f"/api/songs/{sid}").json()
        assert got["status"] == "failed" and got["stage"] == "analyse"
        assert got["error"] == "We couldn't hear any singing in this song."
        assert "no vocals" not in json.dumps(got)  # internal detail stays in the log
        r = c.post(f"/api/songs/{sid}/parodies", json={"lyrics": "line"})
        assert r.status_code == 409 and "couldn't be prepared" in r.json()["detail"]


STEMS = ["instrumental", "vocals"]


@pytest.mark.parametrize("stem", STEMS)
def test_stem_is_encoded_once_and_served(client, stem):
    sid = prepared_song(client)
    r = client.get(f"/api/songs/{sid}/{stem}")
    assert r.status_code == 200 and r.content == b"ID3" + stem.encode()
    assert r.headers["content-type"] == "audio/mpeg"
    assert f"naa_paata%20%28{stem}%29.mp3" in r.headers["content-disposition"]
    client.get(f"/api/songs/{sid}/{stem}")
    assert client.svc.encoded == [f"{stem}.wav"]  # cached after the first request


@pytest.mark.parametrize("stem", STEMS)
def test_stem_can_be_played_from_the_middle(client, stem):
    sid = prepared_song(client)
    r = client.get(f"/api/songs/{sid}/{stem}", headers={"Range": "bytes=3-"})
    assert r.status_code == 206 and r.content == stem.encode()


@pytest.mark.parametrize("stem", STEMS)
def test_stem_before_preparation_is_409(client, stem):
    sid = upload(client).json()["song_id"]
    r = client.get(f"/api/songs/{sid}/{stem}")
    assert r.status_code == 409 and r.json()["detail"] == "This song is still being prepared. Please wait a moment."


@pytest.mark.parametrize("stem", STEMS)
def test_stem_after_files_expired_is_410(client, stem):
    sid = prepared_song(client)
    (client.svc.files.song_dir(sid) / f"{stem}.wav").unlink()
    r = client.get(f"/api/songs/{sid}/{stem}")
    assert r.status_code == 410 and r.json()["detail"] == "This song's files have expired. Please add it again."


@pytest.mark.parametrize("stem", STEMS)
def test_stem_of_unknown_song_is_404(client, stem):
    assert client.get("/api/songs/" + "0" * 32 + f"/{stem}").status_code == 404


def test_failed_vocals_encode_is_friendly_and_can_be_retried(client):
    sid = prepared_song(client)
    working = client.svc.encode_mp3

    def broken(src, dst):
        raise AudioError("ffmpeg failed: disk full")

    client.svc.encode_mp3 = broken
    r = client.get(f"/api/songs/{sid}/vocals")
    assert r.status_code == 500 and r.json() == {"detail": "We couldn't read that audio."}
    client.svc.encode_mp3 = working
    assert client.get(f"/api/songs/{sid}/vocals").status_code == 200


def test_simultaneous_vocals_requests_share_one_encode(client):
    sid = prepared_song(client)
    quick, started, release = client.svc.encode_mp3, threading.Event(), threading.Event()

    def slow(src, dst):
        started.set()
        release.wait(5)
        return quick(src, dst)

    client.svc.encode_mp3 = slow
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(client.get, f"/api/songs/{sid}/vocals")
        assert started.wait(5)
        second = pool.submit(client.get, f"/api/songs/{sid}/vocals")
        threading.Timer(0.2, release.set).start()
        assert [first.result().content, second.result().content] == [b"ID3vocals"] * 2
    assert client.svc.encoded == ["vocals.wav"]


# -- parodies ------------------------------------------------------------


LYRICS = "[00:21] మా అమ్మ వంట అదుర్సింది\nరోజూ ఇడ్లీ దోసె"


def test_parody_end_to_end(client):
    sid = prepared_song(client)
    r = client.post(f"/api/songs/{sid}/parodies", json={"lyrics": LYRICS, "pitch_shift": 2, "vocal_gain_db": -1.5})
    assert r.status_code == 202
    body = r.json()
    assert body["status"] == "queued" and body["queue_position"] == 0
    pid = body["parody_id"]

    queued = client.get(f"/api/parodies/{pid}").json()
    assert queued["status"] == "queued" and queued["download_url"] is None
    assert queued["eta_seconds"] == 120 and queued["song_id"] == sid
    assert client.get(f"/api/parodies/{pid}/download").status_code == 409

    client.svc.worker.run_once()
    got = client.get(f"/api/parodies/{pid}").json()
    assert got["status"] == "done" and got["progress"] == 100.0 and got["eta_seconds"] is None
    assert list(got["timings"]) == ["align", "guide", "convert", "mix"]
    assert got["download_url"] == f"/api/parodies/{pid}/download"

    first_stage = client.svc.worker.pipelines[JobKind.PARODY].stages[0]
    assert first_stage.params == [
        {"song_id": sid, "lyrics": LYRICS, "pitch_shift": 2.0, "vocal_gain_db": -1.5, "title": "naa_paata"}
    ]
    stored = client.svc.parodies.get(pid)
    assert stored.lyrics == LYRICS and stored.pitch_shift == 2.0

    dl = client.get(got["download_url"])
    assert dl.status_code == 200 and dl.content == b"ID3mp3"
    assert dl.headers["content-disposition"].startswith("attachment;")
    assert "naa_paata%20%28AI%20parody%29.mp3" in dl.headers["content-disposition"]


def test_parody_eta_uses_recent_render_times(client):
    sid = prepared_song(client)
    first = client.post(f"/api/songs/{sid}/parodies", json={"lyrics": "one"}).json()["parody_id"]
    client.svc.worker.run_once()
    client.svc.parodies.mark_done(first, {"align": 1.0, "guide": 20.0, "convert": 60.0, "mix": 9.0})
    second = client.post(f"/api/songs/{sid}/parodies", json={"lyrics": "two"}).json()["parody_id"]
    third = client.post(f"/api/songs/{sid}/parodies", json={"lyrics": "three"}).json()
    assert third["queue_position"] == 1
    assert client.get(f"/api/parodies/{second}").json()["eta_seconds"] == 90
    assert client.get(f"/api/parodies/{third['parody_id']}").json()["eta_seconds"] == 180


def test_parody_before_song_is_prepared_is_409(client):
    sid = upload(client).json()["song_id"]
    r = client.post(f"/api/songs/{sid}/parodies", json={"lyrics": "line"})
    assert r.status_code == 409


def test_parody_of_unknown_song_is_404(client):
    r = client.post("/api/songs/" + "0" * 32 + "/parodies", json={"lyrics": "line"})
    assert r.status_code == 404


def test_parody_after_song_files_expired_is_410(client):
    sid = prepared_song(client)
    shutil.rmtree(client.svc.files.song_dir(sid))
    assert client.post(f"/api/songs/{sid}/parodies", json={"lyrics": "line"}).status_code == 410


@pytest.mark.parametrize(
    "body, message",
    [
        ({"lyrics": "   \n  "}, "Please type your lyrics first."),
        ({}, "Please include lyrics."),
        ({"lyrics": "a" * 5001}, "Lyrics are too long. Please keep them under 5000 characters."),
        ({"lyrics": "\n".join(["పాట"] * 201)}, "Please use at most 200 lines of lyrics."),
        ({"lyrics": "line", "pitch_shift": 13}, "Pitch shift must be between -12 and 12 semitones."),
        ({"lyrics": "line", "vocal_gain_db": -20}, "Vocal volume must be between -12 and 12 dB."),
    ],
)
def test_bad_parody_requests_get_friendly_errors(client, body, message):
    sid = prepared_song(client)
    r = client.post(f"/api/songs/{sid}/parodies", json=body)
    assert r.status_code == 422
    assert r.json() == {"detail": message}
    assert len(client.svc.queue) == 0


def test_failed_parody_reports_stage_and_friendly_error(tmp_path):
    pipes = make_pipelines(StageName.CONVERT, ConversionError("CUDA out of memory at layer 12"))
    with make_client(tmp_path, pipes) as c:
        sid = prepared_song(c)
        pid = c.post(f"/api/songs/{sid}/parodies", json={"lyrics": "line"}).json()["parody_id"]
        c.svc.worker.run_once()
        got = c.get(f"/api/parodies/{pid}").json()
        assert got["status"] == "failed" and got["stage"] == "convert"
        assert got["error"] == "Voice conversion failed. Please retry." and got["download_url"] is None
        assert "CUDA" not in json.dumps(got)
        r = c.get(f"/api/parodies/{pid}/download")
        assert r.status_code == 409 and r.json()["detail"] == "This parody didn't finish, so there's nothing to download."


def test_crash_inside_a_stage_shows_generic_message(tmp_path):
    with make_client(tmp_path, make_pipelines(StageName.GUIDE, RuntimeError("boom"))) as c:
        sid = prepared_song(c)
        pid = c.post(f"/api/songs/{sid}/parodies", json={"lyrics": "line"}).json()["parody_id"]
        c.svc.worker.run_once()
        assert c.get(f"/api/parodies/{pid}").json()["error"] == "Something went wrong. Please try again."


def test_unknown_parody_is_404(client):
    assert client.get("/api/parodies/" + "0" * 32).status_code == 404
    assert client.get("/api/parodies/" + "0" * 32 + "/download").status_code == 404


def test_expired_parody_download_is_410(client):
    sid = prepared_song(client)
    pid = client.post(f"/api/songs/{sid}/parodies", json={"lyrics": "line"}).json()["parody_id"]
    client.svc.worker.run_once()
    client.svc.files.parody_mp3(pid).unlink()
    assert client.get(f"/api/parodies/{pid}/download").status_code == 410


# -- app ---------------------------------------------------------------


def test_health(client):
    assert client.get("/api/health").json() == {"gpu": False, "models_loaded": False, "queue_length": 0}
    upload(client)
    client.svc.warm_up = WarmUpReport(loaded=["separator", "converter"])
    assert client.get("/api/health").json() == {"gpu": False, "models_loaded": True, "queue_length": 1}
    client.svc.warm_up = WarmUpReport(loaded=["separator"], failed={"converter": "no checkout"})
    assert client.get("/api/health").json()["models_loaded"] is False


def test_startup_fails_jobs_left_by_a_previous_run(tmp_path):
    with make_client(tmp_path) as c:
        sid = upload(c).json()["song_id"]  # queued, never run
    with make_client(tmp_path) as c:
        got = c.get(f"/api/songs/{sid}").json()
        assert got["status"] == "failed"
        assert got["error"] == "LyriX restarted while this was waiting. Please try again."


def test_unexpected_route_error_is_friendly(client):
    def broken(_id):
        raise RuntimeError("database is locked")

    client.svc.songs.get = broken
    with TestClient(client.app, raise_server_exceptions=False) as c:
        r = c.get("/api/songs/" + "0" * 32)
    assert r.status_code == 500 and r.json() == {"detail": "Something went wrong. Please try again."}


def test_importing_main_builds_no_app():
    import lyrix.main as main

    assert main._app is None


def test_cors_is_off_by_default(client):
    r = client.get("/api/health", headers={"Origin": "https://lyrix.netlify.app"})
    assert r.status_code == 200
    assert "access-control-allow-origin" not in r.headers


def test_cors_allows_the_configured_frontend(tmp_path):
    with make_client(tmp_path, cors_origins=["https://lyrix.netlify.app/"]) as c:
        ok = c.get("/api/health", headers={"Origin": "https://lyrix.netlify.app"})
        assert ok.headers["access-control-allow-origin"] == "https://lyrix.netlify.app"
        preflight = c.options(
            "/api/songs",
            headers={"Origin": "https://lyrix.netlify.app", "Access-Control-Request-Method": "POST"},
        )
        assert preflight.status_code == 200
        other = c.get("/api/health", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in other.headers
