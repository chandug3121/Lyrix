"""The GPU smoke test harness, run with fake stages and engines (no GPU)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lyrix.config import Settings
from lyrix.domain.errors import ConversionError
from lyrix.domain.models import StageName
from lyrix.domain.values import AudioClip
from lyrix.engines.registry import WarmUpReport
from lyrix.jobs.pipeline import JobKind, Pipeline, Stage
from lyrix.smoke import (
    PARODY_ID,
    SAMPLE_LYRICS,
    SONG_ID,
    STAGE_BUDGET,
    TARGET_SECONDS,
    GpuInfo,
    SmokeReport,
    SmokeTest,
    main,
    parse_args,
    settings_from_args,
)
from lyrix.stages.fetch import UploadSource

from test_job_pipelines import SR, Store, build

REPO = Path(__file__).resolve().parents[2]


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class TimedStage(Stage):
    """Takes ``seconds`` on the fake clock and records the context it saw."""

    def __init__(self, name, seconds, clock, seen, meta=None, error=None):
        self.name, self.seconds, self.clock, self.seen = name, seconds, clock, seen
        self.meta, self.error = meta or {}, error

    def run(self, ctx):
        self.seen.append((self.name, ctx))
        self.clock.now += self.seconds
        if self.error:
            raise self.error
        ctx.meta.update(self.meta)


def fake_pipelines(clock, seen, times=None, meta=None, errors=None):
    times = {s: 1.0 for s in StageName} | (times or {})
    meta, errors = meta or {}, errors or {}

    def stage(name):
        return TimedStage(name, times[name], clock, seen, meta.get(name), errors.get(name))

    song = Pipeline("song", [stage(StageName.FETCH), stage(StageName.SEPARATE), stage(StageName.ANALYSE)], clock=clock)
    parody = Pipeline(
        "parody", [stage(StageName.ALIGN), stage(StageName.GUIDE), stage(StageName.CONVERT), stage(StageName.MIX)], clock=clock
    )
    return {JobKind.SONG: song, JobKind.PARODY: parody}


class FakeProbe:
    def __init__(self, info=None):
        self.info, self.resets = info, 0

    def reset(self):
        self.resets += 1

    def read(self):
        return self.info


class FakeRegistry:
    def __init__(self, clock, seconds=12.0, failed=None):
        self.clock, self.seconds, self.failed = clock, seconds, failed or {}

    def warm_up(self):
        self.clock.now += self.seconds
        return WarmUpReport(loaded=["separator"], failed=dict(self.failed))


def settings(**kw):
    return Settings(_env_file=None, **kw)


@pytest.fixture
def song_file(tmp_path):
    path = tmp_path / "naa_paata.mp3"
    path.write_bytes(b"mp3 bytes")
    return path


def smoke(clock, pipelines, **kw):
    kw.setdefault("gpu_probe", FakeProbe(GpuInfo("RTX 3060", 5.4)))
    return SmokeTest(settings(device="cpu"), pipelines=pipelines, clock=clock, **kw)


# -- running the jobs -----------------------------------------------------------


def test_runs_song_then_parody_and_times_every_stage(tmp_path, song_file):
    clock, seen = Clock(), []
    pipes = fake_pipelines(clock, seen, meta={StageName.FETCH: {"duration": 30.0, "title": "naa paata"}})
    report = smoke(clock, pipes).run(song_file, clip_seconds=None, workdir=tmp_path / "work")
    assert [name for name, _ in seen] == list(StageName)
    assert report.error is None and set(report.timings) == {s.value for s in StageName}
    assert report.song_seconds == 3.0 and report.parody_seconds == 4.0 and report.total_seconds == 7.0
    assert report.clip_seconds == 30.0  # the fetch stage's decoded length

    song_ctx, parody_ctx = seen[0][1], seen[3][1]
    source = song_ctx.param("source")
    assert isinstance(source, UploadSource) and source.data == b"mp3 bytes" and source.filename == "naa_paata.mp3"
    assert song_ctx.workdir == tmp_path / "work" / "songs" / SONG_ID
    assert parody_ctx.workdir == tmp_path / "work" / "parodies" / PARODY_ID
    assert parody_ctx.song_dir == song_ctx.workdir
    assert parody_ctx.param("song_id") == SONG_ID and parody_ctx.param("lyrics") == SAMPLE_LYRICS
    assert parody_ctx.param("title") == "naa paata (smoke test)"


def test_given_lyrics_are_used(tmp_path, song_file):
    clock, seen = Clock(), []
    smoke(clock, fake_pipelines(clock, seen)).run(song_file, "నా పాట", clip_seconds=None, workdir=tmp_path)
    assert seen[3][1].param("lyrics") == "నా పాట"


def test_clip_is_cut_from_the_song_before_fetching(tmp_path, song_file):
    clock, seen, saved = Clock(), [], {}
    full = AudioClip(np.tile(np.arange(60, dtype=np.float32)[:, None] / 60, (1, 2)).repeat(100, axis=0), 100)

    def saver(clip, path):
        saved["clip"] = clip
        path.write_bytes(b"cut wav")
        return path

    test = smoke(clock, fake_pipelines(clock, seen), loader=lambda p: full, saver=saver)
    report = test.run(song_file, clip_seconds=20.0, start=10.0, workdir=tmp_path)
    assert saved["clip"].duration == pytest.approx(20.0)
    assert saved["clip"].samples[0, 0] == pytest.approx(10 / 60)
    assert seen[0][1].param("source") == UploadSource("naa_paata.wav", b"cut wav")
    assert report.clip_seconds == pytest.approx(20.0)


def test_clip_starting_past_the_end_is_a_friendly_failure(tmp_path, song_file):
    clock, seen = Clock(), []
    full = AudioClip(np.zeros(1000, dtype=np.float32), 100)  # 10 s
    report = smoke(clock, fake_pipelines(clock, seen), loader=lambda p: full).run(
        song_file, clip_seconds=30.0, start=15.0, workdir=tmp_path
    )
    assert report.error.startswith("setup: The clip starts after the song ends.")
    assert seen == [] and not report.passed


def test_model_loading_is_timed_apart_from_the_jobs(tmp_path, song_file):
    clock, seen = Clock(), []
    registry = FakeRegistry(clock, failed={"converter": "seed-vc checkout not found"})
    probe = FakeProbe()
    report = smoke(clock, fake_pipelines(clock, seen), registry=registry, gpu_probe=probe).run(
        song_file, clip_seconds=None, workdir=tmp_path
    )
    assert report.model_load_seconds == 12.0 and report.total_seconds == 7.0
    assert "converter did not load: seed-vc checkout not found" in report.warnings
    assert probe.resets == 1  # peak memory counts the jobs, not the loading


def test_stage_failure_is_reported_with_the_stage(tmp_path, song_file):
    clock, seen = Clock(), []
    pipes = fake_pipelines(clock, seen, errors={StageName.CONVERT: ConversionError("cuda oom", "Voice conversion failed.")})
    report = smoke(clock, pipes).run(song_file, clip_seconds=None, workdir=tmp_path)
    assert report.error == "convert: Voice conversion failed. (cuda oom)"
    assert "guide" in report.timings and "convert" not in report.timings
    assert not report.passed and report.gpu == GpuInfo("RTX 3060", 5.4)


def test_engines_and_warnings_come_from_job_meta(tmp_path, song_file):
    clock, seen = Clock(), []
    meta = {
        StageName.SEPARATE: {"separator": "centre-cancel"},
        StageName.CONVERT: {"converter": "seed-vc", "converted_seconds": 21.5},
        StageName.MIX: {"output_path": str(tmp_path / "parody.mp3")},
    }
    test = SmokeTest(settings(device="cuda", speed="fast"), pipelines=fake_pipelines(clock, seen, meta=meta), gpu_probe=FakeProbe(), clock=clock)
    report = test.run(song_file, clip_seconds=None, workdir=tmp_path)
    assert report.engines["separator"] == "centre-cancel" and report.engines["converter"] == "seed-vc"
    assert report.engines["speed"] == "fast" and report.engines["seedvc_steps"] == 10
    assert report.output_path == str(tmp_path / "parody.mp3")
    assert any("centre-cancel" in w for w in report.warnings)
    assert any("CUDA isn't available" in w for w in report.warnings)


def test_temporary_folder_is_removed_and_no_output_path_kept(song_file):
    clock, seen = Clock(), []
    report = smoke(clock, fake_pipelines(clock, seen, meta={StageName.MIX: {"output_path": "/tmp/x.mp3"}})).run(
        song_file, clip_seconds=None
    )
    assert report.output_path is None
    assert not seen[0][1].workdir.exists()


def test_missing_song_file_raises(tmp_path):
    clock = Clock()
    with pytest.raises(FileNotFoundError):
        smoke(clock, fake_pipelines(clock, [])).run(tmp_path / "nope.mp3")


def test_real_stages_with_fake_engines_end_to_end(tmp_path):
    """The real pipelines (every stage) with fake engines, as the GPU run uses them."""
    store = Store()
    _, song, parody, _ = build(tmp_path / "unused", store)
    song_path = tmp_path / "naa_paata.mp3"
    song_path.write_bytes(b"bytes")
    test = SmokeTest(
        settings(device="cpu"),
        pipelines={JobKind.SONG: song, JobKind.PARODY: parody},
        gpu_probe=FakeProbe(),
        job_loader=store.load,
    )
    report = test.run(song_path, "ఒకటి\nరెండు\nమూడు", clip_seconds=None, workdir=tmp_path / "work")
    assert report.error is None, report.error
    assert set(report.timings) == {s.value for s in StageName}
    assert report.clip_seconds == pytest.approx(10.0)
    assert report.engines["converter"] == "fake-vc" and report.engines["phrase_count"] == 3
    assert Path(report.output_path).is_file()


# -- the report -------------------------------------------------------------------


def report_with(clip=30.0, **times):
    return SmokeReport(clip_seconds=clip, timings={k: float(v) for k, v in times.items()})


def test_projection_scales_to_a_four_minute_song():
    r = report_with(fetch=1, separate=3, analyse=0.5, align=0.01, guide=2, convert=8, mix=0.5)
    assert r.scale == 8.0
    assert r.projected(StageName.CONVERT) == 64.0
    assert r.projected_seconds == pytest.approx(round(15.01 * 8, 1))
    assert r.passed and r.slow_stages == [] and r.tips == []


def test_over_budget_names_the_slowest_stage_first():
    r = report_with(separate=5, guide=4, convert=20)  # 40 s, 32 s, 160 s for 4 minutes
    assert r.projected_seconds == 232.0 and not r.passed
    assert r.slow_stages == [StageName.CONVERT, StageName.SEPARATE, StageName.GUIDE]
    assert "LYRIX_SEEDVC_STEPS" in r.tips[0] and "LYRIX_DEMUCS" in r.tips[1] and "LYRIX_TTS_WORKERS" in r.tips[2]


def test_report_with_no_timings_or_error_does_not_pass():
    assert not SmokeReport(clip_seconds=30.0).passed
    assert not SmokeReport(clip_seconds=30.0, timings={"fetch": 0.1}, error="fetch: bad").passed


def test_report_text_and_json():
    r = report_with(fetch=1, convert=22)
    r.gpu = GpuInfo("NVIDIA GeForce RTX 3060 Laptop GPU", 6.1)
    r.model_load_seconds = 14.2
    text = r.format()
    assert "RTX 3060" in text and "6.10 GB" in text and "14.2 s" in text
    assert "OVER BUDGET" in text and "convert" in text and "slow" in text and "Tip:" in text
    d = r.to_dict()
    assert d["projected_4min"] == {"fetch": 8.0, "convert": 176.0} and d["target_seconds"] == TARGET_SECONDS
    assert d["gpu"] == {"name": "NVIDIA GeForce RTX 3060 Laptop GPU", "peak_gb": 6.1}
    json.dumps(d)  # serialisable
    assert "PASS" in report_with(fetch=1).format()
    failed = report_with(fetch=1)
    failed.error = "separate: no voice"
    assert "FAILED: separate: no voice" in failed.format()


def test_budget_matches_the_design_total():
    assert sum(STAGE_BUDGET.values()) <= TARGET_SECONDS


# -- command line -----------------------------------------------------------------


class CannedSmoke:
    def __init__(self, report, mp3=None):
        self.report, self.mp3, self.calls = report, mp3, []

    def run(self, song, lyrics, clip_seconds, start, workdir):
        self.calls.append(dict(song=song, lyrics=lyrics, clip_seconds=clip_seconds, start=start, workdir=workdir))
        if self.mp3 is not None and workdir is not None:
            Path(workdir).mkdir(parents=True, exist_ok=True)
            out = Path(workdir) / "parody.mp3"
            out.write_bytes(self.mp3)
            self.report.output_path = str(out)
        return self.report


def test_main_exit_codes_and_json(tmp_path, song_file, capsys):
    fast = CannedSmoke(report_with(fetch=1, convert=5))
    assert main([str(song_file), "--json", str(tmp_path / "r.json")], smoke=fast) == 0
    assert "PASS" in capsys.readouterr().out
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["passed"] is True
    assert fast.calls[0]["clip_seconds"] == 30.0 and fast.calls[0]["workdir"] is None

    assert main([str(song_file)], smoke=CannedSmoke(report_with(convert=30))) == 1
    broken = report_with(fetch=1)
    broken.error = "fetch: bad file"
    assert main([str(song_file)], smoke=CannedSmoke(broken)) == 2


def test_main_reads_lyrics_and_whole_song_flag(tmp_path, song_file):
    lyrics = tmp_path / "lyrics.txt"
    lyrics.write_text("కొత్త పాట\nరెండో లైన్", encoding="utf-8")
    canned = CannedSmoke(report_with(fetch=1))
    main([str(song_file), "--lyrics", str(lyrics), "--clip", "0", "--start", "5"], smoke=canned)
    assert canned.calls[0]["lyrics"] == "కొత్త పాట\nరెండో లైన్"
    assert canned.calls[0]["clip_seconds"] is None and canned.calls[0]["start"] == 5.0


def test_main_copies_the_mp3_and_cleans_its_scratch_folder(tmp_path, song_file):
    canned = CannedSmoke(report_with(fetch=1), mp3=b"ID3 mp3")
    out = tmp_path / "out" / "parody.mp3"
    assert main([str(song_file), "--out", str(out)], smoke=canned) == 0
    assert out.read_bytes() == b"ID3 mp3" and canned.report.output_path == str(out)
    assert not Path(canned.calls[0]["workdir"]).exists()


def test_main_keeps_files_when_asked(tmp_path, song_file):
    canned = CannedSmoke(report_with(fetch=1), mp3=b"x")
    main([str(song_file), "--keep", str(tmp_path / "keep")], smoke=canned)
    assert (tmp_path / "keep" / "parody.mp3").is_file()


def test_main_missing_inputs(tmp_path, song_file, capsys):
    assert main([str(tmp_path / "nope.mp3")], smoke=CannedSmoke(report_with())) == 2
    assert main([str(song_file), "--lyrics", str(tmp_path / "none.txt")], smoke=CannedSmoke(report_with())) == 2
    assert "Could not read lyrics" in capsys.readouterr().err


def test_flags_override_the_environment(monkeypatch):
    monkeypatch.setenv("LYRIX_SEEDVC_STEPS", "30")
    monkeypatch.setenv("LYRIX_DEVICE", "cuda")
    s = settings_from_args(parse_args(["song.mp3", "--speed", "fast", "--device", "cpu"]))
    assert s.speed == "fast" and s.device == "cpu"
    assert s.seedvc_steps == 30  # the environment's explicit value beats the profile
    assert settings_from_args(parse_args(["song.mp3", "--steps", "12"])).seedvc_steps == 12


def test_script_runs_without_heavy_imports():
    script = REPO / "scripts" / "smoke.py"
    out = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, check=True)
    assert "3-minute target" in out.stdout
    code = "import sys, lyrix.smoke; print(any(m in sys.modules for m in ('torch', 'demucs', 'pyworld')))"
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=REPO / "backend")
    assert res.stdout.strip() == "False"
