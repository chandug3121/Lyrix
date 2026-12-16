from pathlib import Path

import numpy as np
import pytest

from lyrix.config import Settings
from lyrix.domain.errors import TtsError
from lyrix.domain.models import StageName
from lyrix.domain.values import AudioClip
from lyrix.jobs.pipeline import Job, JobContext, JobKind, Pipeline, Stage


class Step(Stage):
    def __init__(self, name, weight=1.0, error=None, log=None):
        self.name, self.weight, self.error, self.log = name, weight, error, log if log is not None else []

    def run(self, ctx):
        self.log.append(self.name)
        ctx.report(self.name, 50)
        if self.error:
            raise self.error
        return f"{self.name.value} ok"


class Clock:
    def __init__(self, step=2.0):
        self.t, self.step = 0.0, step

    def __call__(self):
        self.t += self.step
        return self.t


def ctx_for(tmp_path, **params):
    return JobContext(Job(JobKind.PARODY, "p1", params), tmp_path / "job", Settings(data_dir=tmp_path))


def test_runs_stages_in_order_times_them_and_keeps_results(tmp_path):
    log = []
    stages = [Step(StageName.ALIGN, log=log), Step(StageName.GUIDE, log=log)]
    ctx = ctx_for(tmp_path)
    result = Pipeline("parody", stages, clock=Clock(2.0)).run(ctx)
    assert log == [StageName.ALIGN, StageName.GUIDE]
    assert result.timings == {"align": 2.0, "guide": 2.0}
    assert result.total_seconds == 4.0
    assert result.results[StageName.GUIDE] == "guide ok"
    assert ctx.progress == 100.0


def test_overall_progress_follows_weights_and_never_goes_back(tmp_path):
    seen = []
    stages = [Step(StageName.GUIDE, weight=1.0), Step(StageName.CONVERT, weight=3.0)]
    Pipeline("parody", stages).run(ctx_for(tmp_path), on_progress=lambda s, p: seen.append((s, p)))
    assert (StageName.GUIDE, 12.5) in seen  # half of a quarter
    assert (StageName.GUIDE, 25.0) in seen
    assert (StageName.CONVERT, 62.5) in seen  # quarter + half of three quarters
    assert seen[-1] == (StageName.CONVERT, 100.0)
    values = [p for _, p in seen]
    assert values == sorted(values)


def test_failure_propagates_and_leaves_failed_stage_on_ctx(tmp_path):
    log = []
    stages = [
        Step(StageName.ALIGN, log=log),
        Step(StageName.GUIDE, error=TtsError("down"), log=log),
        Step(StageName.CONVERT, log=log),
    ]
    ctx = ctx_for(tmp_path)
    with pytest.raises(TtsError):
        Pipeline("parody", stages).run(ctx)
    assert ctx.stage is StageName.GUIDE
    assert log == [StageName.ALIGN, StageName.GUIDE]
    assert list(ctx.timings) == ["align"]


def test_resume_from_failed_stage_skips_earlier_ones(tmp_path):
    log = []
    stages = [Step(n, log=log) for n in (StageName.ALIGN, StageName.GUIDE, StageName.CONVERT, StageName.MIX)]
    seen = []
    Pipeline("parody", stages).run(ctx_for(tmp_path), start_at=StageName.CONVERT, on_progress=lambda s, p: seen.append(p))
    assert log == [StageName.CONVERT, StageName.MIX]
    assert seen[0] == 50.0  # two of four equal stages already done


def test_resume_from_unknown_stage_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        Pipeline("song", [Step(StageName.FETCH)]).run(ctx_for(tmp_path), start_at=StageName.MIX)


@pytest.mark.parametrize(
    "stages",
    [[], [Step(StageName.FETCH), Step(StageName.FETCH)], [Step(StageName.FETCH, weight=0)]],
)
def test_bad_pipelines_are_rejected(stages):
    with pytest.raises(ValueError):
        Pipeline("x", stages)


def test_context_params_report_clamps_and_song_dir_default(tmp_path):
    ctx = ctx_for(tmp_path, lyrics="పాట")
    assert ctx.param("lyrics") == "పాట" and ctx.param("missing", 3) == 3
    assert ctx.song_dir == ctx.workdir
    seen = []
    ctx._listener = lambda s, p: seen.append(p)
    ctx.report(StageName.MIX, 140)
    ctx.reporter(StageName.MIX)(-5)
    assert seen == [100.0, 0.0]


def test_context_loads_each_clip_once_and_prefers_kept_clips(tmp_path):
    calls = []

    def loader(path):
        calls.append(Path(path).name)
        return AudioClip(np.zeros(10, dtype=np.float32), 8000)

    ctx = JobContext(Job(JobKind.SONG, "s1"), tmp_path, Settings(data_dir=tmp_path), loader=loader)
    a = ctx.clip(tmp_path / "song.wav")
    assert ctx.clip(tmp_path / "song.wav") is a
    kept = AudioClip(np.ones(5, dtype=np.float32), 8000)
    ctx.keep(tmp_path / "vocals.wav", kept)
    assert ctx.clip(tmp_path / "vocals.wav") is kept
    assert calls == ["song.wav"]
    ctx.forget_clips()
    ctx.clip(tmp_path / "song.wav")
    assert calls == ["song.wav", "song.wav"]
