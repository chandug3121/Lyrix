"""Database tables, repositories, the worker listener, FileStore and cleanup."""

import os
import time
from datetime import timedelta

import pytest

from lyrix.config import Settings
from lyrix.domain.errors import AnalysisError
from lyrix.domain.models import JobStatus, SourceKind, StageName, utcnow
from lyrix.jobs.pipeline import JobContext, JobKind, Pipeline, Stage
from lyrix.jobs.queue import GpuWorker, JobQueue, folder_context_factory
from lyrix.storage.files import Cleaner, FileStore
from lyrix.storage.repository import RESTART_MESSAGE, Database, ParodyRepository, RepositoryListener, SongRepository


@pytest.fixture
def repos(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'db' / 'lyrix.db'}")
    db.create_tables()
    yield SongRepository(db), ParodyRepository(db)
    db.dispose()


def test_song_record_lifecycle(repos):
    songs, _ = repos
    song = songs.create(SourceKind.UPLOAD, "naa_paata.mp3")
    assert len(song.id) == 32 and song.status is JobStatus.QUEUED and song.progress == 0
    songs.mark_running(song.id)
    songs.update_progress(song.id, StageName.SEPARATE, 41.234)
    got = songs.get(song.id)
    assert got.status is JobStatus.RUNNING and got.stage is StageName.SEPARATE and got.progress == 41.2
    assert got.started_at is not None
    songs.mark_done(song.id, "Naa Paata", 201.5, 24)
    got = songs.get(song.id)
    assert (got.status, got.progress, got.title, got.duration_s, got.phrase_count) == (
        JobStatus.DONE,
        100.0,
        "Naa Paata",
        201.5,
        24,
    )
    assert got.finished_at is not None
    assert songs.get("nope") is None


def test_progress_writes_skip_tiny_steps_but_not_stage_changes(repos):
    songs, _ = repos
    sid = songs.create(SourceKind.YOUTUBE, "https://youtu.be/x").id
    songs.update_progress(sid, StageName.FETCH, 10.0)
    songs.update_progress(sid, StageName.FETCH, 10.4)  # too small to write
    assert songs.get(sid).progress == 10.0
    songs.update_progress(sid, StageName.SEPARATE, 10.4)
    assert songs.get(sid).stage is StageName.SEPARATE and songs.get(sid).progress == 10.4


def test_parody_record_keeps_lyrics_and_timings(repos):
    songs, parodies = repos
    sid = songs.create(SourceKind.UPLOAD, "a.mp3").id
    p = parodies.create(sid, "మా అమ్మ వంట\nరోజూ ఇడ్లీ", pitch_shift=-2, vocal_gain_db=1.5)
    parodies.mark_done(p.id, {"align": 0.1, "convert": 60.2})
    got = parodies.get(p.id)
    assert got.lyrics == "మా అమ్మ వంట\nరోజూ ఇడ్లీ" and got.pitch_shift == -2 and got.vocal_gain_db == 1.5
    assert got.timings == {"align": 0.1, "convert": 60.2}
    assert [x.id for x in parodies.for_song(sid)] == [p.id]
    assert parodies.done_timings() == [{"align": 0.1, "convert": 60.2}]


def test_parody_needs_an_existing_song(repos):
    _, parodies = repos
    with pytest.raises(Exception):
        parodies.create("0" * 32, "line")


def test_mark_failed_keeps_stage_and_user_message(repos):
    songs, _ = repos
    sid = songs.create(SourceKind.UPLOAD, "a.mp3").id
    songs.update_progress(sid, StageName.ANALYSE, 50)
    songs.mark_failed(sid, None, "We couldn't hear any singing in this song.")
    got = songs.get(sid)
    assert got.status is JobStatus.FAILED and got.stage is StageName.ANALYSE
    assert got.error == "We couldn't hear any singing in this song."


def test_fail_unfinished_after_a_restart(repos):
    songs, parodies = repos
    queued = songs.create(SourceKind.UPLOAD, "a.mp3").id
    running = songs.create(SourceKind.UPLOAD, "b.mp3").id
    done = songs.create(SourceKind.UPLOAD, "c.mp3").id
    songs.mark_running(running)
    songs.mark_done(done, "c", 10, 3)
    assert songs.fail_unfinished() == 2
    assert songs.get(queued).error == RESTART_MESSAGE and songs.get(running).status is JobStatus.FAILED
    assert songs.get(done).status is JobStatus.DONE
    assert parodies.fail_unfinished() == 0


class Meta(Stage):
    name = StageName.FETCH

    def run(self, ctx: JobContext):
        ctx.report(self.name, 50)
        ctx.meta.update(title="Paata", duration=12.5)


class Count(Stage):
    name = StageName.ANALYSE

    def __init__(self, fail=False):
        self.fail = fail

    def run(self, ctx: JobContext):
        if self.fail:
            raise AnalysisError("silence")
        ctx.meta["phrase_count"] = 7


def test_listener_records_worker_events(tmp_path, repos):
    songs, parodies = repos
    q = JobQueue()
    pipes = {JobKind.SONG: Pipeline("song", [Meta(), Count()])}
    worker = GpuWorker(q, pipes, folder_context_factory(Settings(data_dir=tmp_path)), RepositoryListener(songs, parodies))
    sid = songs.create(SourceKind.UPLOAD, "a.mp3").id
    q.submit(JobKind.SONG, sid)
    worker.run_once()
    got = songs.get(sid)
    assert (got.status, got.title, got.duration_s, got.phrase_count, got.progress) == (
        JobStatus.DONE,
        "Paata",
        12.5,
        7,
        100.0,
    )

    worker.pipelines[JobKind.SONG] = Pipeline("song", [Meta(), Count(fail=True)])
    bad = songs.create(SourceKind.UPLOAD, "b.mp3").id
    q.submit(JobKind.SONG, bad)
    worker.run_once()
    got = songs.get(bad)
    assert got.status is JobStatus.FAILED and got.stage is StageName.ANALYSE
    assert got.error == AnalysisError.user_message


# -- files and cleanup ---------------------------------------------------


def test_file_store_paths_and_id_check(tmp_path):
    files = FileStore(Settings(data_dir=tmp_path))
    sid = "a" * 32
    assert files.song_dir(sid) == tmp_path / "songs" / sid
    assert files.parody_mp3(sid) == tmp_path / "parodies" / sid / "parody.mp3"
    assert files.instrumental_wav(sid).name == "instrumental.wav"
    for bad in ["../etc", "A" * 32, "", "a" * 31 + "/"]:
        with pytest.raises(ValueError):
            files.song_dir(bad)


def _age(folder, hours):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "x.wav").write_bytes(b"x")
    t = time.time() - hours * 3600
    os.utime(folder, (t, t))


def test_purge_older_than_keeps_new_and_kept_folders(tmp_path):
    files = FileStore(Settings(data_dir=tmp_path))
    old, new, kept = "1" * 32, "2" * 32, "3" * 32
    _age(files.song_dir(old), 30)
    _age(files.song_dir(new), 1)
    _age(files.parody_dir(kept), 30)
    removed = files.purge_older_than(timedelta(hours=24), keep={kept})
    assert removed == [old]
    assert not files.song_dir(old).exists() and files.song_dir(new).exists() and files.parody_dir(kept).exists()


def test_cleaner_removes_expired_jobs_but_not_active_ones(tmp_path, repos):
    songs, parodies = repos
    files = FileStore(Settings(data_dir=tmp_path))
    later = utcnow() + timedelta(hours=25)
    cleaner = Cleaner(files, songs, parodies, timedelta(hours=24), clock=lambda: later)

    old_song = songs.create(SourceKind.UPLOAD, "old.mp3").id
    songs.mark_done(old_song, "old", 10, 2)
    old_parody = parodies.create(old_song, "line").id
    parodies.mark_done(old_parody, {})
    busy_song = songs.create(SourceKind.UPLOAD, "busy.mp3").id
    songs.mark_done(busy_song, "busy", 10, 2)
    running = parodies.create(busy_song, "line").id
    parodies.mark_running(running)
    stray = "f" * 32
    for d in [files.song_dir(old_song), files.parody_dir(old_parody), files.song_dir(busy_song), files.parody_dir(running)]:
        _age(d, 1)  # folders are fresh on disk, but the rows are past retention
    _age(files.song_dir(stray), 30)

    report = cleaner.run_once()
    assert report.parodies == 1 and report.songs == 1
    assert set(report.folders) == {old_song, old_parody, stray}
    assert songs.get(old_song) is None and parodies.get(old_parody) is None
    # the song with a running parody, and the parody itself, stay
    assert songs.get(busy_song) is not None and files.song_dir(busy_song).exists()
    assert parodies.get(running) is not None and files.parody_dir(running).exists()


def test_cleaner_thread_starts_and_stops(tmp_path, repos):
    songs, parodies = repos
    cleaner = Cleaner(FileStore(Settings(data_dir=tmp_path)), songs, parodies, timedelta(hours=24), interval_seconds=0.01)
    cleaner.start()
    time.sleep(0.05)
    cleaner.stop()
    assert cleaner._thread is None
