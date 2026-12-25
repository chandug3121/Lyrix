"""The takedown address for the page, and removing a song or parody by hand."""

import logging

import pytest
from pydantic import ValidationError
from test_api import make_client, prepared_song

from lyrix.config import Settings
from lyrix.main import build_services, create_app
from lyrix.takedown import main


@pytest.fixture
def client(tmp_path):
    with make_client(tmp_path) as c:
        yield c


def finished_parody(client, song_id):
    pid = client.post(f"/api/songs/{song_id}/parodies", json={"lyrics": "ఒకటి"}).json()["parody_id"]
    client.svc.worker.run_once()
    return pid


def run(client, *args):
    return main(args, settings=client.svc.settings)


def test_site_info_for_the_takedown_page(tmp_path):
    with make_client(tmp_path / "a") as c:
        assert c.get("/api/site").json() == {"contact_email": None, "retention_hours": 24}
    with make_client(tmp_path / "b", contact_email=" help@lyrix.example ", retention_hours=6) as c:
        assert c.get("/api/site").json() == {"contact_email": "help@lyrix.example", "retention_hours": 6}


def test_contact_email_is_checked(monkeypatch):
    monkeypatch.setenv("LYRIX_CONTACT_EMAIL", "")
    assert Settings(_env_file=None).contact_email is None
    for bad in ("not an email", "a@b", "a@b.com?bcc=x@y.com"):
        with pytest.raises(ValidationError):
            Settings(contact_email=bad)


def test_public_server_without_contact_warns(tmp_path, caplog):
    def warnings(**settings):
        caplog.clear()
        svc = build_services(Settings(data_dir=tmp_path, **settings), pipelines={})
        with caplog.at_level(logging.WARNING, "lyrix.main"):
            create_app(svc, background=False)
        svc.db.dispose()
        return "LYRIX_CONTACT_EMAIL" in caplog.text

    site = ["https://lyrix.example"]
    assert warnings(cors_origins=site)
    assert not warnings(cors_origins=site, contact_email="help@lyrix.example")
    assert not warnings()


def test_page_link_removes_only_that_parody(client, capsys):
    sid = prepared_song(client)
    gone, kept = finished_parody(client, sid), finished_parody(client, sid)
    assert run(client, f"https://lyrix.example/?song={sid}&parody={gone}") == 0
    assert gone in capsys.readouterr().out
    assert client.get(f"/api/parodies/{gone}/download").status_code == 404
    assert not client.svc.files.parody_dir(gone).exists()
    assert client.get(f"/api/parodies/{kept}/download").status_code == 200
    assert client.get(f"/api/songs/{sid}").status_code == 200


@pytest.mark.parametrize("link, flags", [("/api/parodies/{p}/download", ["--song"]), ("{s}", [])])
def test_removing_the_song_removes_every_parody_of_it(client, capsys, link, flags):
    sid, other = prepared_song(client), prepared_song(client)
    pids = [finished_parody(client, sid), finished_parody(client, sid)]
    assert run(client, link.format(p=pids[0], s=sid), *flags) == 0
    assert "2 parodies" in capsys.readouterr().out
    assert client.svc.songs.all_ids() == {other} and client.svc.parodies.all_ids() == set()
    assert not client.svc.files.song_dir(sid).exists()
    assert client.svc.files.song_dir(other).is_dir()


@pytest.mark.parametrize("link, message", [("https://lyrix.example/", "isn't a LyriX link"), ("0" * 32, "expired")])
def test_unknown_links_remove_nothing(client, capsys, link, message):
    assert run(client, link) == 1
    assert message in capsys.readouterr().err


def test_a_job_in_progress_is_left_alone(client, capsys):
    sid = prepared_song(client)
    client.post(f"/api/songs/{sid}/parodies", json={"lyrics": "ఒకటి"})
    assert run(client, sid) == 1
    assert "still being made" in capsys.readouterr().err
    assert client.get(f"/api/songs/{sid}").status_code == 200


def test_folder_that_cannot_be_deleted_is_reported(client, capsys, monkeypatch):
    pid = finished_parody(client, prepared_song(client))
    monkeypatch.setattr("lyrix.storage.files.shutil.rmtree", lambda path: (_ for _ in ()).throw(OSError("busy")))
    assert run(client, pid) == 1
    assert pid in capsys.readouterr().err
    assert client.get(f"/api/parodies/{pid}").status_code == 404
