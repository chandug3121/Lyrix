"""Word-level timing: the WhisperX engine (faked), phrase tightening and
how the aligner uses the words."""

import json
import sys
import types

import numpy as np
import pytest

from lyrix.config import Settings
from lyrix.domain.errors import WordTimingError
from lyrix.domain.values import AudioClip, Phrase, Word
from lyrix.engines.registry import ModelRegistry, build_word_timer
from lyrix.engines.words import WhisperXTimer, WordTimer, words_from_aligned
from lyrix.jobs.pipeline import Job, JobContext, JobKind
from lyrix.stages.align import LINES_FILE, AlignStage, LyricAligner, fit_phrases, load_lines
from lyrix.stages.analyse import AnalyseStage
from lyrix.stages.wordtiming import (
    WORDS_FILE,
    Break,
    best_break,
    load_words,
    save_words,
    snap_to_word,
    tighten_phrases,
    word_breaks,
)

from test_analyse import FakeTracker, fake_saver, vocal


def settings(**kw):
    return Settings(_env_file=None, **kw)


def w(text, start, end, score=None):
    return Word(text, start, end, score)


# -- value object -------------------------------------------------------------


def test_word_rejects_bad_times_and_knows_its_middle():
    assert w("a", 1.0, 2.0).middle == 1.5
    with pytest.raises(ValueError):
        Word("a", 2.0, 1.0)
    with pytest.raises(ValueError):
        Word("a", -0.1, 1.0)


# -- reading WhisperX output --------------------------------------------------


def test_words_from_aligned_drops_unplaced_words_and_sorts():
    result = {
        "word_segments": [
            {"word": " రెండు ", "start": 2.0, "end": 2.5, "score": 0.9},
            {"word": "ఒకటి", "start": 1.0, "end": 1.4, "score": float("nan")},
            {"word": "2024"},  # digits the aligner can't place
            {"word": "x", "start": float("nan"), "end": 3.0},
            {"word": "  ", "start": 3.0, "end": 3.2},
            {"word": "చివర", "start": 9.5, "end": 11.0},
        ]
    }
    words = words_from_aligned(result, duration=10.0)
    assert [x.text for x in words] == ["ఒకటి", "రెండు", "చివర"]
    assert words[0].score is None and words[1].score == 0.9
    assert (words[2].start, words[2].end) == (9.5, 10.0)  # clamped to the song


def test_words_from_aligned_falls_back_to_segment_words():
    result = {"segments": [{"words": [{"word": "a", "start": 0.5, "end": 0.9}]}, {"words": []}]}
    assert words_from_aligned(result) == [w("a", 0.5, 0.9)]
    assert words_from_aligned(None) == []


# -- WhisperXTimer with a fake whisperx ---------------------------------------


class FakeAsr:
    def __init__(self, segments):
        self.segments, self.calls = segments, []

    def transcribe(self, audio, batch_size, language):
        self.calls.append((audio.dtype, audio.ndim, audio.size, batch_size, language))
        return {"segments": self.segments, "language": language}


def fake_whisperx(monkeypatch, segments=None, align_error=None):
    mod = types.ModuleType("whisperx")
    seen = {"load_model": [], "load_align_model": [], "align": []}
    asr = FakeAsr([{"text": "...", "start": 0.0, "end": 1.0}] if segments is None else segments)

    def load_model(name, device, compute_type, language):
        seen["load_model"].append((name, device, compute_type, language))
        return asr

    def load_align_model(language_code, device, model_name=None):
        seen["load_align_model"].append((language_code, device, model_name))
        return "aligner", {"language": language_code}

    def align(segs, model, meta, audio, device, return_char_alignments=False):
        if align_error:
            raise align_error
        seen["align"].append((model, meta, audio.size, device, return_char_alignments))
        return {"word_segments": [{"word": "పాట", "start": 0.2, "end": 0.6, "score": 0.8}]}

    mod.load_model, mod.load_align_model, mod.align = load_model, load_align_model, align
    monkeypatch.setitem(sys.modules, "whisperx", mod)
    return seen, asr


def test_whisperx_timer_without_whisperx_raises_friendly_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "whisperx", None)
    assert not WhisperXTimer.available()
    with pytest.raises(WordTimingError) as err:
        WhisperXTimer(device="cpu").time_words(vocal([(0.0, 1.0)], 2))
    assert "set up" in err.value.user_message


def test_whisperx_timer_feeds_16k_mono_telugu_and_loads_once(monkeypatch):
    seen, asr = fake_whisperx(monkeypatch)
    timer = WhisperXTimer(device="cuda", model_name="large-v3", batch_size=4)
    assert timer.available()
    clip = vocal([(0.0, 1.5)], 2)
    assert timer.time_words(clip) == [w("పాట", 0.2, 0.6, 0.8)]
    timer.time_words(clip)
    assert seen["load_model"] == [("large-v3", "cuda", "float16", "te")]
    assert seen["load_align_model"] == [("te", "cuda", None)]
    assert asr.calls[0] == (np.float32, 1, 32000, 4, "te")
    assert seen["align"][0] == ("aligner", {"language": "te"}, 32000, "cuda", False)


def test_whisperx_timer_uses_int8_on_cpu_and_custom_align_model(monkeypatch):
    seen, _ = fake_whisperx(monkeypatch)
    WhisperXTimer(device="cpu", model_name="small", align_model="my/te-ctc").load()
    assert seen["load_model"] == [("small", "cpu", "int8", "te")]
    assert seen["load_align_model"] == [("te", "cpu", "my/te-ctc")]


def test_whisperx_timer_hearing_nothing_returns_no_words(monkeypatch):
    seen, _ = fake_whisperx(monkeypatch, segments=[])
    assert WhisperXTimer(device="cpu").time_words(vocal([(0.0, 1.0)], 2)) == []
    assert seen["align"] == []


def test_whisperx_timer_wraps_engine_crashes(monkeypatch):
    fake_whisperx(monkeypatch, align_error=RuntimeError("CUDA out of memory"))
    with pytest.raises(WordTimingError, match="out of memory"):
        WhisperXTimer(device="cpu").time_words(vocal([(0.0, 1.0)], 2))


# -- tightening phrases -------------------------------------------------------

WORDS = [w("a", 1.2, 2.0), w("b", 2.1, 3.0), w("c", 3.1, 4.0), w("d", 5.0, 6.0), w("e", 6.1, 8.0)]


def test_tighten_trims_to_words_and_splits_at_a_breath():
    out = tighten_phrases([Phrase(1.0, 9.0)], WORDS)
    assert out == [Phrase(1.15, 4.05), Phrase(4.95, 8.05)]


def test_tighten_keeps_phrases_without_words():
    assert tighten_phrases([Phrase(12.0, 20.0)], WORDS) == [Phrase(12.0, 20.0)]
    assert tighten_phrases([Phrase(1.0, 9.0)], []) == [Phrase(1.0, 9.0)]


def test_tighten_never_leaves_slivers():
    words = [w("a", 1.0, 3.0), w("b", 3.8, 4.0)]  # a long pause, then a tiny word
    assert tighten_phrases([Phrase(0.5, 4.5)], words) == [Phrase(0.95, 4.05)]
    lone = tighten_phrases([Phrase(0.0, 5.0)], [w("o", 2.0, 2.1)])
    assert len(lone) == 1 and lone[0].length == pytest.approx(0.6) and lone[0].start <= 2.0


def test_tighten_stays_inside_the_phrase():
    out = tighten_phrases([Phrase(1.0, 3.0)], [w("a", 0.98, 1.5), w("b", 1.6, 3.2)])
    assert out == [Phrase(1.0, 3.0)]


# -- breaks and snapping ------------------------------------------------------


def test_word_breaks_and_best_break():
    breaks = word_breaks(WORDS)
    assert breaks[0] == Break(2.05, 0.1) and breaks[2] == Break(4.5, 1.0)
    assert best_break(Phrase(1.0, 9.0), breaks) == 4.5  # the long pause, inside the middle half
    assert best_break(Phrase(1.0, 9.0), [Break(1.5, 2.0)]) is None  # too near the edge
    assert best_break(Phrase(0.0, 4.0), [Break(1.8, 0.1), Break(2.3, 0.1)]) == 1.8  # tie: nearer the middle wins


def test_snap_to_word_only_when_close():
    assert snap_to_word(4.9, WORDS) == 5.0
    assert snap_to_word(4.5, WORDS) == 4.5
    assert snap_to_word(4.9, []) == 4.9


def test_words_file_round_trip_missing_and_corrupt(tmp_path):
    save_words(tmp_path, [w("పాట", 1.0, 1.5, 0.7)])
    assert load_words(tmp_path) == [w("పాట", 1.0, 1.5, 0.7)]
    (tmp_path / WORDS_FILE).write_text("{not json")
    assert load_words(tmp_path) == []
    assert load_words(tmp_path / "nowhere") == []


# -- the aligner with words ---------------------------------------------------


def test_fit_phrases_splits_at_a_word_break():
    assert fit_phrases(2, [Phrase(1.0, 9.0)], word_breaks(WORDS)) == [Phrase(1.0, 4.5), Phrase(4.5, 9.0)]
    assert fit_phrases(2, [Phrase(1.0, 9.0)]) == [Phrase(1.0, 5.0), Phrase(5.0, 9.0)]  # no words: the middle


def test_aligner_uses_word_breaks_and_snaps_timestamps():
    aligner = LyricAligner()
    lines = aligner.align("one\ntwo", [Phrase(1.0, 9.0)], 20.0, WORDS)
    assert [(l.start, l.end) for l in lines] == [(1.0, 4.35), (4.5, 9.0)]
    timed = aligner.align("[00:04.8] here", [Phrase(1.0, 9.0)], 20.0, WORDS)
    assert timed[0].start == 5.0
    assert aligner.align("[00:04.8] here", [Phrase(1.0, 9.0)], 20.0)[0].start == 4.8


# -- stages -------------------------------------------------------------------

SONG = [(1.0, 9.0), (12.0, 20.0)]


class FakeWordTimer(WordTimer):
    def __init__(self, words=WORDS, error=None):
        self.words, self.error, self.calls = list(words), error, 0

    def time_words(self, vocals):
        self.calls += 1
        if self.error:
            raise self.error
        return self.words


def test_analyse_stage_saves_words_and_tightens_phrases(tmp_path):
    timer = FakeWordTimer()
    out = AnalyseStage(FakeTracker(), fake_saver, word_timer=timer).analyse(vocal(SONG, 24), tmp_path)
    assert timer.calls == 1
    assert out.phrases == [Phrase(1.15, 4.05), Phrase(4.95, 8.05), Phrase(12.0, 20.0)]
    assert out.words == WORDS and out.words_path == tmp_path / WORDS_FILE
    assert load_words(tmp_path) == WORDS
    assert len(json.loads((tmp_path / "phrases.json").read_text())["phrases"]) == 3


@pytest.mark.parametrize("error", [WordTimingError("whisperx is not installed"), RuntimeError("boom")])
def test_analyse_stage_carries_on_when_word_timing_fails(tmp_path, error):
    (tmp_path / WORDS_FILE).write_text('{"words": []}')  # left over from an earlier prepare
    out = AnalyseStage(FakeTracker(), fake_saver, word_timer=FakeWordTimer(error=error)).analyse(vocal(SONG, 24), tmp_path)
    assert out.phrases == [Phrase(1.0, 9.0), Phrase(12.0, 20.0)]
    assert out.words == [] and out.words_path is None
    assert not (tmp_path / WORDS_FILE).exists()


def test_analyse_stage_records_word_count(tmp_path):
    clip = vocal(SONG, 24)
    ctx = JobContext(Job(JobKind.SONG, "s1", {}), tmp_path, settings(), loader=lambda p: clip)
    AnalyseStage(FakeTracker(), fake_saver, word_timer=FakeWordTimer()).run(ctx)
    assert ctx.meta["word_count"] == 5 and ctx.meta["phrase_count"] == 3


@pytest.mark.parametrize("with_words", [True, False])
def test_align_stage_reads_the_songs_words(tmp_path, with_words):
    song_dir, work = tmp_path / "song", tmp_path / "parody"
    timer = FakeWordTimer() if with_words else None
    AnalyseStage(FakeTracker(), fake_saver, word_timer=timer).analyse(vocal([(1.0, 9.0)], 12), song_dir)
    ctx = JobContext(
        Job(JobKind.PARODY, "p1", {"lyrics": "[00:04.85] one"}),
        work,
        settings(),
        song_dir=song_dir,
        loader=lambda p: AudioClip(np.zeros((12 * 100, 2)), 100),
    )
    AlignStage().run(ctx)
    assert (work / LINES_FILE).exists() and ctx.meta["word_timed"] is with_words
    assert load_lines(work)[0].start == (5.0 if with_words else 4.85)


# -- settings and registry ----------------------------------------------------


def test_word_timer_follows_settings():
    timer = build_word_timer(settings(device="cpu", whisper_model="medium", whisper_batch_size=2, whisper_align_model="x/y"))
    assert isinstance(timer, WhisperXTimer)
    assert (timer.device, timer.model_name, timer.batch_size, timer.align_model, timer.compute_type) == (
        "cpu",
        "medium",
        2,
        "x/y",
        "int8",
    )
    assert build_word_timer(settings(word_timing=False)) is None
    assert build_word_timer(settings(whisper_compute_type="int8_float16")).compute_type == "int8_float16"


@pytest.mark.parametrize("speed, model", [("fast", "small"), ("balanced", "large-v3"), ("quality", "large-v3")])
def test_speed_profiles_pick_the_whisper_model(speed, model):
    assert settings(speed=speed).whisper_model == model
    assert settings(speed="fast", whisper_model="medium").whisper_model == "medium"


class LoadingTimer(FakeWordTimer):
    def __init__(self):
        super().__init__()
        self.loads = 0

    def load(self):
        self.loads += 1


def _registry(s, timer_factory):
    from test_registry import FakeConv, FakeSep

    return ModelRegistry(s, lambda _: FakeSep(), lambda _: FakeConv(), timer_factory)


def test_registry_builds_word_timer_once_and_warms_it_up():
    built = []
    timer = LoadingTimer()
    reg = _registry(settings(), lambda s: built.append(1) or timer)
    assert reg.word_timer is reg.word_timer and built == [1]
    report = reg.warm_up()
    assert report.ok and report.loaded == ["separator", "converter", "word timer"] and timer.loads == 1


def test_registry_without_word_timing_skips_it():
    reg = _registry(settings(word_timing=False), build_word_timer)
    assert reg.word_timer is None and reg.warm_up().loaded == ["separator", "converter"]


def test_registry_notes_missing_whisperx(monkeypatch):
    monkeypatch.setitem(sys.modules, "whisperx", None)
    report = _registry(settings(device="cpu"), build_word_timer).warm_up()
    assert report.failed == {"word timer": "whisperx is not installed"}


def test_server_analyse_stage_gets_the_word_timer():
    from lyrix.main import build_pipelines

    timer = FakeWordTimer()
    s = settings()
    pipes = build_pipelines(s, _registry(s, lambda _: timer))
    analyse = next(st for st in pipes[JobKind.SONG].stages if isinstance(st, AnalyseStage))
    assert analyse.word_timer is timer
