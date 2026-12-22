"""Moving phrase boundaries: the rules, the file, the API and the next render."""

import json

import numpy as np
import pytest
from test_api import client, prepared_song, upload  # noqa: F401  (client is a fixture)

from lyrix.domain.errors import PhraseEditError
from lyrix.domain.values import Phrase
from lyrix.stages.align import LyricAligner
from lyrix.stages.analyse import MELODY_FILE, PHRASES_FILE, load_analysis
from lyrix.stages.phrases import MIN_PHRASE_SECONDS, load_phrases, reset_phrases, save_phrases

DETECTED = [Phrase(1.0, 3.0), Phrase(4.0, 6.5)]
MOVED = [Phrase(1.2, 3.4), Phrase(3.4, 6.0)]


@pytest.fixture
def song_dir(tmp_path):
    meta = {
        "phrases": [{"start": p.start, "end": p.end} for p in DETECTED],
        "melody_frame_period": 0.01,
        "guide_voice": "male",
        "reference_segments": [],
    }
    (tmp_path / PHRASES_FILE).write_text(json.dumps(meta), encoding="utf-8")
    np.save(tmp_path / MELODY_FILE, np.zeros(10, dtype=np.float32))
    return tmp_path


def test_saved_edits_are_what_the_render_reads(song_dir):
    result = save_phrases(song_dir, MOVED, 30.0)
    assert result.edited and result.phrases == MOVED
    analysis = load_analysis(song_dir)
    assert analysis.phrases == MOVED
    assert analysis.guide_voice.value == "male" and analysis.melody.frame_period == 0.01  # rest of the file kept
    assert [p.name for p in song_dir.glob("*.part")] == []


def test_reset_restores_the_detected_phrases_after_several_edits(song_dir):
    save_phrases(song_dir, MOVED, 30.0)
    save_phrases(song_dir, [Phrase(0.0, 2.0), Phrase(5.0, 7.0)], 30.0)
    assert reset_phrases(song_dir).phrases == DETECTED
    assert load_phrases(song_dir).phrases == DETECTED and not load_phrases(song_dir).edited
    assert reset_phrases(song_dir).phrases == DETECTED  # nothing to undo is fine


def test_dragging_everything_back_counts_as_unedited(song_dir):
    save_phrases(song_dir, MOVED, 30.0)
    assert save_phrases(song_dir, DETECTED, 30.0).edited is False
    assert "detected" not in json.loads((song_dir / PHRASES_FILE).read_text())


@pytest.mark.parametrize(
    "phrases, message",
    [
        ([Phrase(1.0, 3.0)], "don't match the song"),
        ([Phrase(1.0, 1.3), Phrase(4.0, 6.5)], "Phrase 1 is too short"),
        ([Phrase(1.0, 4.5), Phrase(4.0, 6.5)], "Phrases 1 and 2 overlap."),
        ([Phrase(4.0, 6.5), Phrase(1.0, 3.0)], "Phrases 1 and 2 overlap."),
        ([Phrase(1.0, 3.0), Phrase(4.0, 31.0)], "ends after the song does"),
    ],
)
def test_bad_edits_are_refused_and_change_nothing(song_dir, phrases, message):
    before = (song_dir / PHRASES_FILE).read_text()
    with pytest.raises(PhraseEditError) as err:
        save_phrases(song_dir, phrases, 30.0)
    assert message in err.value.user_message
    assert (song_dir / PHRASES_FILE).read_text() == before


def test_detected_end_just_past_the_reported_length_can_be_saved(song_dir):
    assert save_phrases(song_dir, [Phrase(1.5, 3.0), DETECTED[1]], 6.48).edited


def test_unreadable_file_is_a_friendly_error(tmp_path):
    (tmp_path / PHRASES_FILE).write_text('{"phrases": [{"start": 5, "end": 1}]}')
    with pytest.raises(PhraseEditError, match="unreadable"):
        load_phrases(tmp_path)


def test_shortest_allowed_phrase_still_gets_its_own_line():
    phrases = [Phrase(1.0, 3.0), Phrase(4.1, 4.1 + MIN_PHRASE_SECONDS), Phrase(6.0, 8.0)]
    lines = LyricAligner().align("a\nb\nc", phrases, 30.0)
    assert [(l.text, l.start) for l in lines] == [("a", 1.0), ("b", 4.1), ("c", 6.0)]


# -- API -----------------------------------------------------------------


def put(client, sid, *spans):  # noqa: F811
    return client.put(f"/api/songs/{sid}/phrases", json={"phrases": [{"start": s, "end": e} for s, e in spans]})


def test_edit_then_reload_then_reset(client):  # noqa: F811
    sid = prepared_song(client)
    assert client.get(f"/api/songs/{sid}").json()["phrases_edited"] is False

    r = put(client, sid, (1.25, 3.5), (3.5, 6.5))
    want = [{"index": 0, "start": 1.25, "end": 3.5}, {"index": 1, "start": 3.5, "end": 6.5}]
    assert r.status_code == 200 and r.json() == {"phrases": want, "phrases_edited": True}
    song = client.get(f"/api/songs/{sid}").json()
    assert song["phrases"] == want and song["phrases_edited"] is True

    r = client.delete(f"/api/songs/{sid}/phrases")
    assert r.status_code == 200 and r.json()["phrases_edited"] is False
    assert r.json()["phrases"][0] == {"index": 0, "start": 1.0, "end": 3.0}


def test_refused_edits_have_friendly_messages(client):  # noqa: F811
    sid = prepared_song(client)
    r = put(client, sid, (1, 5), (4, 6))
    assert r.status_code == 400 and r.json() == {"detail": "Phrases 1 and 2 overlap."}
    r = put(client, sid, (3, 1), (4, 6))
    assert r.status_code == 422 and r.json() == {"detail": "Each phrase must end after it starts."}
    r = client.put(
        f"/api/songs/{sid}/phrases",
        content='{"phrases": [{"start": 1, "end": 1e999}]}',
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 422
    assert client.get(f"/api/songs/{sid}").json()["phrases_edited"] is False


def test_edits_need_a_prepared_song_with_files(client):  # noqa: F811
    assert put(client, "0" * 32, (1, 3)).status_code == 404
    waiting = upload(client).json()["song_id"]
    assert put(client, waiting, (1, 3)).status_code == 409
    assert client.delete(f"/api/songs/{waiting}/phrases").status_code == 409
    client.svc.worker.run_once()
    client.svc.files.remove(client.svc.files.song_dir(waiting))
    assert put(client, waiting, (1, 3), (4, 6)).status_code == 410
