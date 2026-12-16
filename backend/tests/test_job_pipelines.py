"""Both pipelines end to end, with every real stage and fake engines."""

import json
from pathlib import Path

import numpy as np
import pytest

from lyrix.config import Settings
from lyrix.domain.errors import FetchError
from lyrix.domain.models import PARODY_STAGES, SONG_STAGES, JobStatus, StageName
from lyrix.domain.values import AudioClip, Melody
from lyrix.engines.converter import VoiceConverter
from lyrix.engines.pitch import PitchTracker
from lyrix.engines.retune import WorldRetuner
from lyrix.engines.separator import Separation, Separator
from lyrix.engines.tts import TtsEngine
from lyrix.jobs.pipeline import Job, JobContext, JobKind, Pipeline
from lyrix.jobs.queue import GpuWorker, JobBoard, JobQueue, folder_context_factory
from lyrix.stages.align import LINES_FILE, AlignStage
from lyrix.stages.analyse import AnalyseStage, envelope_db
from lyrix.stages.convert import ConvertStage
from lyrix.stages.fetch import FetchStage, UploadSource
from lyrix.stages.guide import GuideStage
from lyrix.stages.mix import PARODY_FILE, MixStage
from lyrix.stages.separate import SeparateStage

SR = 8000
FP = 0.01
SPANS = [(1.0, 3.0), (4.0, 6.0), (7.0, 9.5)]


def song_clip(seconds=10.0):
    t = np.arange(int(seconds * SR)) / SR
    voice = np.zeros_like(t)
    for a, b in SPANS:
        m = (t >= a) & (t < b)
        voice[m] = 0.4 * np.sin(2 * np.pi * 220 * t[m])
    music = 0.2 * np.sin(2 * np.pi * 55 * t)
    return np.stack([voice, music], axis=1).astype(np.float32)  # channel 0 = voice, 1 = music


class Store:
    """In-memory audio files: savers write here, the job context loads from here."""

    def __init__(self):
        self.clips = {}
        self.loads = []
        self.tags = {}

    def save(self, clip, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(b"audio")
        self.clips[Path(path)] = clip
        return Path(path)

    def save_tagged(self, clip, path, tags):
        self.tags[Path(path)] = tags
        return self.save(clip, path)

    def load(self, path):
        self.loads.append(Path(path).name)
        return self.clips[Path(path)]


class FakeSeparator(Separator):
    name = "fake-sep"

    def separate(self, clip):
        s = clip.samples
        vocals = np.repeat(s[:, :1], 2, axis=1)
        inst = np.repeat(s[:, 1:], 2, axis=1)
        return Separation(AudioClip(vocals, clip.sr), AudioClip(inst, clip.sr))


class FakeTracker(PitchTracker):
    def track(self, vocals):
        db = envelope_db(vocals.mono().samples[:, 0], vocals.sr, FP)
        return Melody(np.where(db > -30, 220.0, 0.0), FP)


class FakeTts(TtsEngine):
    name = "fake-tts"

    def speak(self, text, voice):
        return AudioClip(0.3 * np.ones(SR // 2, dtype=np.float32), SR)


class FakeRetuner(WorldRetuner):
    def __init__(self):
        super().__init__(sr=SR)
        self.semitones = []

    def sing(self, speech, f0, frame_period=None, semitones=0.0):
        self.semitones.append(semitones)
        n = int(round(len(f0) * (frame_period or self.frame_period) * self.sr))
        t = np.arange(n) / self.sr
        return AudioClip(0.3 * np.sin(2 * np.pi * 330 * t), self.sr)


class FakeConverter(VoiceConverter):
    name = "fake-vc"

    def convert(self, guide, reference):
        return AudioClip(guide.mono().samples[:, 0] * 0.5, guide.sr)


def build(tmp_path, store, retuner=None):
    settings = Settings(data_dir=tmp_path)
    song = Pipeline(
        "song",
        [
            FetchStage(settings, loader=lambda p: AudioClip(song_clip(), SR), saver=store.save),
            SeparateStage(FakeSeparator(), saver=store.save),
            AnalyseStage(FakeTracker(), saver=store.save),
        ],
    )
    parody = Pipeline(
        "parody",
        [
            AlignStage(),
            GuideStage(FakeTts(), retuner or FakeRetuner(), saver=store.save, out_sr=SR),
            ConvertStage(FakeConverter(), saver=store.save),
            MixStage(saver=store.save_tagged),
        ],
    )
    make = folder_context_factory(settings)

    def factory(job):
        ctx = make(job)
        ctx.loader = store.load
        return ctx

    return settings, song, parody, factory


def test_pipelines_cover_the_design_stages(tmp_path):
    _, song, parody, _ = build(tmp_path, Store())
    assert tuple(song.stage_names) == SONG_STAGES
    assert tuple(parody.stage_names) == PARODY_STAGES


def test_song_then_parody_through_the_worker(tmp_path):
    store = Store()
    retuner = FakeRetuner()
    settings, song, parody, factory = build(tmp_path, store, retuner)
    board = JobBoard()
    q = JobQueue()
    worker = GpuWorker(q, {JobKind.SONG: song, JobKind.PARODY: parody}, factory, board)

    q.submit(JobKind.SONG, "s1", {"source": UploadSource("naa_paata.mp3", b"bytes")})
    q.submit(
        JobKind.PARODY,
        "p1",
        {"song_id": "s1", "lyrics": "ఒకటి\nరెండు\nమూడు", "pitch_shift": 2, "vocal_gain_db": 0, "title": "Naa Paata"},
    )
    worker.run_once()
    s = board.get("s1")
    assert s.status is JobStatus.DONE, s.error
    assert s.meta["title"] == "naa paata" and s.meta["phrase_count"] == 3
    assert [p["index"] for p in s.meta["phrases"]] == [0, 1, 2]
    assert set(s.timings) == {"fetch", "separate", "analyse"}
    song_dir = settings.songs_dir / "s1"
    assert {"song.wav", "vocals.wav", "instrumental.wav", "reference.wav", "phrases.json", "melody.npy"} <= {
        p.name for p in song_dir.iterdir()
    }
    assert store.loads == []  # every clip was handed over in memory

    worker.run_once()
    p = board.get("p1")
    assert p.status is JobStatus.DONE, p.error
    assert set(p.timings) == {"align", "guide", "convert", "mix"}
    assert p.meta["line_count"] == 3 and p.meta["converter"] == "fake-vc"
    out = settings.parodies_dir / "p1" / PARODY_FILE
    assert p.meta["output_path"] == str(out) and out.is_file()
    assert store.tags[out]["title"] == "Naa Paata (AI parody)"
    assert retuner.semitones == [2.0, 2.0, 2.0]
    lines = json.loads((settings.parodies_dir / "p1" / LINES_FILE).read_text(encoding="utf-8"))["lines"]
    assert [l["text"] for l in lines] == ["ఒకటి", "రెండు", "మూడు"]
    mixed = store.clips[out]
    assert mixed.frames == 10 * SR and mixed.channels == 2
    # a fresh job context loads the song's stems from disk (here: the store)
    assert set(store.loads) == {"instrumental.wav", "reference.wav", "vocals.wav"}


def test_parody_resumes_from_failed_stage_using_files_on_disk(tmp_path):
    store = Store()
    settings, song, parody, factory = build(tmp_path, store)
    song.run(factory(Job(JobKind.SONG, "s1", {"source": UploadSource("a.wav", b"x")})))
    params = {"song_id": "s1", "lyrics": "ఒకటి\nరెండు"}
    first = factory(Job(JobKind.PARODY, "p1", params))
    parody.run(first)
    store.clips.pop(settings.parodies_dir / "p1" / PARODY_FILE)

    again = factory(Job(JobKind.PARODY, "p1", params, resume_from=StageName.MIX))
    result = parody.run(again, start_at=StageName.MIX)
    assert list(result.timings) == ["mix"]
    assert settings.parodies_dir / "p1" / PARODY_FILE in store.clips
    assert "new_vocals.wav" in store.loads  # read back from the job folder


def test_song_job_without_source_fails_with_friendly_message(tmp_path):
    store = Store()
    settings, song, parody, factory = build(tmp_path, store)
    q, board = JobQueue(), JobBoard()
    q.submit(JobKind.SONG, "s1")
    GpuWorker(q, {JobKind.SONG: song}, factory, board).run_once()
    assert board.get("s1").status is JobStatus.FAILED
    assert board.get("s1").stage is StageName.FETCH
    assert board.get("s1").error == "Please upload the song again."
