"""``POST /api/songs/{id}/plan``: the line preview, checked against the real ``AlignStage``."""

import json
import shutil
import wave

import pytest
from test_api import FakeAnalyse, FakeFetch, FakeParodyStage, FakeSeparate, make_client, prepared_song, upload

from lyrix.domain.models import StageName
from lyrix.domain.values import AudioClip, Word
from lyrix.jobs.pipeline import JobKind, Pipeline
from lyrix.stages.align import AlignStage
from lyrix.stages.wordtiming import save_words

SR = 8000
SONG_SECONDS = 30.0044  # the database keeps 30.0; the plan must use the file's length


class WavSeparate(FakeSeparate):
    def run(self, ctx):
        super().run(ctx)
        with wave.open(str(ctx.workdir / "instrumental.wav"), "wb") as w:
            w.setparams((2, 2, SR, 0, "NONE", ""))
            w.writeframes(b"\0" * 4 * round(SONG_SECONDS * SR))


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        return AudioClip([[0.0, 0.0]] * w.getnframes(), w.getframerate())


class WavAlign(AlignStage):
    """The real stage, reading the test's WAV without ffmpeg."""

    def run(self, ctx):
        ctx.loader = read_wav
        return super().run(ctx)


@pytest.fixture
def client(tmp_path):
    pipelines = {
        JobKind.SONG: Pipeline("song", [FakeFetch(), WavSeparate(), FakeAnalyse()]),  # phrases 1-3 s and 4-6.5 s
        JobKind.PARODY: Pipeline("parody", [WavAlign(), FakeParodyStage(StageName.MIX)]),
    }
    with make_client(tmp_path, pipelines) as c:
        yield c


def plan(client, sid, lyrics):
    return client.post(f"/api/songs/{sid}/plan", json={"lyrics": lyrics})


def spans(response):
    assert response.status_code == 200, response.text
    return [(l["start"], l["end"]) for l in response.json()["lines"]]


def add_words(client, sid):
    words = [Word("a", 4.1, 4.5), Word("b", 4.6, 4.9), Word("c", 5.3, 6.4)]
    save_words(client.svc.files.song_dir(sid), words)


def test_plan_places_lines_in_typed_order(client):
    sid = prepared_song(client)
    r = plan(client, sid, "  [00:04] రెండు\n\n[00:01.0] ఒకటి \n")
    assert r.status_code == 200
    assert r.json() == {
        "lines": [
            {"text": "రెండు", "start": 4.0, "end": 6.5, "stamped": True},
            {"text": "ఒకటి", "start": 1.0, "end": 3.0, "stamped": True},
        ]
    }


def test_plan_uses_word_timings(client):
    sid = prepared_song(client)
    lyrics = "a\nb\nc"
    assert spans(plan(client, sid, lyrics))[1:] == [(4.0, 5.1), (5.25, 6.5)]  # split at the middle
    add_words(client, sid)
    assert spans(plan(client, sid, lyrics))[1:] == [(4.0, 4.95), (5.1, 6.5)]  # split in the pause
    assert spans(plan(client, sid, "[00:04.3] a")) == [(4.1, 6.5)]  # snapped to the word


def test_plan_follows_edited_phrases(client):
    sid = prepared_song(client)
    edited = [{"start": 1.5, "end": 3}, {"start": 4, "end": 6}]
    assert client.put(f"/api/songs/{sid}/phrases", json={"phrases": edited}).status_code == 200
    assert spans(plan(client, sid, "a\nb")) == [(1.5, 3.0), (4.0, 6.0)]


@pytest.mark.parametrize("words", [False, True])
@pytest.mark.parametrize(
    "lyrics", ["a", "a\nb\nc\nd", "[00:20] late\n[00:05] early\nlast", "x\n[00:02] y\nz", "[00:28] end"]
)
def test_plan_is_what_the_render_does(client, lyrics, words):
    sid = prepared_song(client)
    if words:
        add_words(client, sid)
    planned = plan(client, sid, lyrics).json()["lines"]
    pid = client.post(f"/api/songs/{sid}/parodies", json={"lyrics": lyrics}).json()["parody_id"]
    client.svc.worker.run_once()
    rendered = json.loads((client.svc.files.parody_dir(pid) / "lines.json").read_text(encoding="utf-8"))["lines"]
    assert [{k: l[k] for k in ("text", "start", "end")} for l in sorted(planned, key=lambda l: l["start"])] == rendered


@pytest.mark.parametrize(
    "lyrics, code, message",
    [
        ("  \n ", 422, "Please type your lyrics first."),
        ("\n".join(["పాట"] * 201), 422, "Please use at most 200 lines of lyrics."),
        ("[00:10]", 400, "Please enter at least one lyric line."),
        ("[00:31] a", 400, "A timestamp is later than the end of the song."),
        ("[00:07] a\nb\n[00:07.1] c", 400, "Some timestamps are too close together for the lines between them."),
    ],
)
def test_bad_lyrics_get_the_sentence_the_render_would_give(client, lyrics, code, message):
    sid = prepared_song(client)
    r = plan(client, sid, lyrics)
    assert r.status_code == code and r.json() == {"detail": message}


def test_plan_queues_nothing_and_is_not_limited(client):
    client.svc.parody_limit.limit = 1
    sid = prepared_song(client)
    assert [plan(client, sid, "a").status_code for _ in range(3)] == [200] * 3
    assert len(client.svc.queue) == 0 and not client.svc.parodies.all_ids()


def test_plan_needs_a_prepared_song(client):
    assert plan(client, "0" * 32, "a").status_code == 404
    sid = upload(client).json()["song_id"]
    assert plan(client, sid, "a").status_code == 409


def test_plan_after_files_expired_is_410(client):
    sid = prepared_song(client)
    folder = client.svc.files.song_dir(sid)
    (folder / "instrumental.wav").unlink()
    assert plan(client, sid, "a").status_code == 410
    shutil.rmtree(folder)
    assert plan(client, sid, "a").status_code == 410
