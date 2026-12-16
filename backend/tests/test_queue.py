import threading

import pytest

from lyrix.config import Settings
from lyrix.domain.errors import LyrixError, SeparationError
from lyrix.domain.models import JobStatus, StageName
from lyrix.jobs.pipeline import Job, JobContext, JobKind, Pipeline, Stage
from lyrix.jobs.queue import GpuWorker, JobBoard, JobQueue, QueueClosed, folder_context_factory


class Step(Stage):
    def __init__(self, name, error=None, log=None, event=None):
        self.name, self.error, self.log, self.event = name, error, log if log is not None else [], event
        self.weight = 1.0

    def run(self, ctx):
        self.log.append((ctx.job.id, self.name))
        ctx.report(self.name, 50)
        if self.error:
            raise self.error
        ctx.meta[self.name.value] = True
        if self.event:
            self.event.set()


def test_queue_is_fifo_with_positions():
    q = JobQueue()
    assert q.submit(JobKind.SONG, "a") == 1
    assert q.submit(JobKind.PARODY, "b", {"song_id": "a"}) == 2
    assert q.submit(JobKind.SONG, "a") == 1  # already waiting: not queued twice
    assert len(q) == 2 and q.position("b") == 2 and q.position("zzz") is None
    job = q.get(0)
    assert job.id == "a" and job.kind is JobKind.SONG
    assert q.position("b") == 1
    assert q.get(0).params == {"song_id": "a"}
    assert q.get(0) is None


def test_queue_full_and_closed():
    q = JobQueue(max_size=1)
    q.submit(JobKind.SONG, "a")
    with pytest.raises(LyrixError) as exc:
        q.submit(JobKind.SONG, "b")
    assert "busy" in exc.value.user_message
    q.close()
    with pytest.raises(QueueClosed):
        q.submit(JobKind.SONG, "c")
    assert q.get(0).id == "a"  # waiting jobs can still be drained
    assert q.get(1.0) is None  # returns at once when closed and empty


def test_get_wakes_up_when_a_job_arrives():
    q = JobQueue()
    got = []
    t = threading.Thread(target=lambda: got.append(q.get(5.0)))
    t.start()
    q.submit(JobKind.SONG, "late")
    t.join(5.0)
    assert got and got[0].id == "late"


def worker(tmp_path, stages, listener=None, **kw):
    q = JobQueue()
    pipelines = {JobKind.SONG: Pipeline("song", stages)}
    factory = lambda job: JobContext(job, tmp_path / job.id, Settings(data_dir=tmp_path))
    return q, GpuWorker(q, pipelines, factory, listener or JobBoard(), poll_seconds=0.01, **kw)


def test_run_once_records_progress_and_done(tmp_path):
    q, w = worker(tmp_path, [Step(StageName.FETCH), Step(StageName.SEPARATE)])
    q.submit(JobKind.SONG, "s1")
    assert w.run_once().id == "s1"
    state = w.listener.get("s1")
    assert state.status is JobStatus.DONE and state.progress == 100.0
    assert set(state.timings) == {"fetch", "separate"}
    assert state.meta == {"fetch": True, "separate": True}
    assert (tmp_path / "s1").is_dir()
    assert w.run_once() is None


def test_lyrix_error_is_recorded_with_user_message_and_stage(tmp_path):
    err = SeparationError("cuda oom")
    q, w = worker(tmp_path, [Step(StageName.FETCH), Step(StageName.SEPARATE, error=err)])
    q.submit(JobKind.SONG, "s1")
    w.run_once()
    state = w.listener.get("s1")
    assert state.status is JobStatus.FAILED
    assert state.stage is StageName.SEPARATE
    assert state.error == "Couldn't split the vocals. Try a shorter song."


def test_unexpected_error_shows_generic_message_and_worker_keeps_going(tmp_path):
    hooks = []
    q, w = worker(tmp_path, [Step(StageName.FETCH, error=KeyError("secret detail"))], after_job=lambda: hooks.append(1))
    q.submit(JobKind.SONG, "bad")
    q.submit(JobKind.PARODY, "no-pipeline")
    w.run_once()
    w.run_once()
    assert w.listener.get("bad").error == "Something went wrong. Please try again."
    assert "secret" not in w.listener.get("bad").error
    assert w.listener.get("no-pipeline").status is JobStatus.FAILED
    assert hooks == [1, 1]


def test_resume_from_runs_only_the_rest(tmp_path):
    log = []
    q, w = worker(tmp_path, [Step(StageName.FETCH, log=log), Step(StageName.SEPARATE, log=log)])
    q.submit(JobKind.SONG, "s1", resume_from=StageName.SEPARATE)
    w.run_once()
    assert log == [("s1", StageName.SEPARATE)]


def test_thread_runs_jobs_one_at_a_time_and_stops(tmp_path):
    done = threading.Event()
    log = []
    q, w = worker(tmp_path, [Step(StageName.FETCH, log=log, event=done)])
    w.start()
    w.start()  # second start is a no-op
    assert w.running
    q.submit(JobKind.SONG, "a")
    q.submit(JobKind.SONG, "b")
    for _ in range(200):
        if w.listener.get("b") and w.listener.get("b").status is JobStatus.DONE:
            break
        done.wait(0.05)
    w.stop()
    assert not w.running
    ids = [job for job, _ in log]
    assert ids == ["a", "b"]
    assert w.listener.get("b").status is JobStatus.DONE


def test_folder_context_factory(tmp_path):
    settings = Settings(data_dir=tmp_path)
    make = folder_context_factory(settings)
    song = make(Job(JobKind.SONG, "s1"))
    assert song.workdir == settings.songs_dir / "s1" and song.song_dir == song.workdir
    parody = make(Job(JobKind.PARODY, "p1", {"song_id": "s1"}))
    assert parody.workdir == settings.parodies_dir / "p1" and parody.song_dir == settings.songs_dir / "s1"
    with pytest.raises(LyrixError):
        make(Job(JobKind.PARODY, "p2"))
