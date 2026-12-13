import json

import numpy as np
import pytest

from lyrix.audio import resample, rms
from lyrix.domain.errors import AnalysisError
from lyrix.domain.values import AudioClip, GuideVoice, Melody, Phrase
from lyrix.engines.pitch import PitchTracker, WorldPitchTracker
from lyrix.stages.analyse import (
    MELODY_FILE,
    PHRASES_FILE,
    REFERENCE_FILE,
    AnalyseStage,
    envelope_db,
    find_phrases,
    load_analysis,
    pick_reference,
)

SR = 4000
FP = 0.01


def vocal(spans, total, sr=SR, freq=220.0, amp=0.5, quiet=()):
    """Sine 'singing' inside each (start, end) span, silence elsewhere."""
    x = np.zeros(int(total * sr), dtype=np.float32)
    t = np.arange(x.size) / sr
    for k, (a, b) in enumerate(spans):
        m = (t >= a) & (t < b)
        x[m] = (amp * (0.1 if k in quiet else 1.0)) * np.sin(2 * np.pi * freq * t[m])
    return AudioClip(np.stack([x, x], axis=1), sr)


class FakeTracker(PitchTracker):
    """Pitched (``hz``) wherever the vocal is loud, except in ``unvoiced`` spans."""

    def __init__(self, hz=220.0, unvoiced=()):
        self.hz, self.unvoiced = hz, unvoiced

    def track(self, vocals):
        db = envelope_db(vocals.mono().samples[:, 0], vocals.sr, FP)
        f0 = np.where(db > -30, self.hz, 0.0)
        for a, b in self.unvoiced:
            f0[int(a / FP) : int(b / FP)] = 0.0
        return Melody(f0, FP)


def fake_saver(clip, path):
    np.save(str(path) + ".npy", clip.samples)
    path.write_bytes(b"wav")
    return path


SPANS = [(1.0, 4.0), (4.2, 6.0), (7.0, 12.0), (13.0, 13.3), (15.0, 25.0), (27.0, 40.0)]


# -- audio helpers ---------------------------------------------------------


def test_resample_changes_length_and_keeps_shape():
    x = np.sin(np.linspace(0, 20, 1000)).astype(np.float32)
    y = resample(x, 1000, 500)
    assert y.shape == (500,) and y.dtype == np.float32
    assert resample(np.stack([x, x], 1), 1000, 2000).shape == (2000, 2)
    assert resample(x, 1000, 1000) is x
    assert rms(np.ones(10) * 0.5) == pytest.approx(0.5) and rms(np.zeros(0)) == 0.0


# -- phrases ---------------------------------------------------------------


def test_find_phrases_bridges_short_gaps_and_drops_blips():
    phrases = find_phrases(vocal(SPANS, 42))
    got = [(round(p.start, 1), round(p.end, 1)) for p in phrases]
    # 1-4 and 4.2-6 merge (0.2 s gap); the 0.3 s blip at 13 s is dropped.
    assert got == [(1.0, 6.0), (7.0, 12.0), (15.0, 25.0), (27.0, 40.0)]


def test_find_phrases_on_silence_is_empty():
    assert find_phrases(AudioClip(np.zeros((SR * 3, 2)), SR)) == []
    assert find_phrases(AudioClip(np.zeros((3, 2)), SR)) == []


# -- reference -------------------------------------------------------------


def test_reference_is_20_to_30_seconds_in_song_order():
    clip = vocal(SPANS, 42)
    phrases = find_phrases(clip)
    ref = pick_reference(clip, FakeTracker().track(clip), phrases)
    assert 20.0 <= ref.clip.duration <= 30.0 + 1e-6
    assert ref.clip.channels == 1
    assert [p.start for p in ref.segments] == sorted(p.start for p in ref.segments)
    assert all(any(q.start <= p.start and p.end <= q.end + 1e-6 for q in phrases) for p in ref.segments)


def test_reference_prefers_voiced_and_typical_level_phrases():
    spans = [(0.0, 10.0), (11.0, 21.0), (22.0, 32.0), (33.0, 43.0)]
    clip = vocal(spans, 44, quiet={0})  # first phrase is 20 dB quieter (bleed)
    phrases = [Phrase(a, b) for a, b in spans]
    melody = FakeTracker(unvoiced=[(11.0, 21.0)]).track(clip)  # second is unpitched noise
    ref = pick_reference(clip, melody, phrases)
    assert [p.start for p in ref.segments] == [22.0, 33.0]
    assert ref.clip.duration == pytest.approx(20.0, abs=0.01)


def test_reference_trims_a_long_phrase_to_30_seconds():
    clip = vocal([(0.0, 45.0)], 46)
    ref = pick_reference(clip, FakeTracker().track(clip), [Phrase(0.0, 45.0)])
    assert ref.clip.duration == pytest.approx(30.0, abs=0.01)


def test_short_songs_use_all_their_singing():
    clip = vocal([(0.0, 4.0), (5.0, 9.0)], 10)
    phrases = [Phrase(0.0, 4.0), Phrase(5.0, 9.0)]
    ref = pick_reference(clip, FakeTracker().track(clip), phrases)
    assert ref.clip.duration == pytest.approx(8.0, abs=0.01)
    assert ref.clip.samples[0, 0] == 0.0  # faded in


def test_reference_needs_phrases():
    clip = vocal([], 5)
    with pytest.raises(AnalysisError):
        pick_reference(clip, FakeTracker().track(clip), [])


# -- stage -----------------------------------------------------------------


def test_stage_writes_phrases_melody_reference_and_reloads(tmp_path):
    clip = vocal(SPANS, 42)
    seen = []
    out = AnalyseStage(FakeTracker(hz=150.0), fake_saver).analyse(clip, tmp_path / "song", seen.append)
    assert out.phrase_count == 4
    assert out.guide_voice is GuideVoice.MALE
    assert seen[0] == 0 and seen[-1] == 100 and seen == sorted(seen)
    for name in (PHRASES_FILE, MELODY_FILE, REFERENCE_FILE):
        assert (tmp_path / "song" / name).exists()
    meta = json.loads(out.phrases_path.read_text())
    assert len(meta["phrases"]) == 4 and meta["guide_voice"] == "male" and meta["reference_segments"]

    saved = load_analysis(tmp_path / "song")
    assert saved.phrases == out.phrases
    assert saved.guide_voice is GuideVoice.MALE
    assert saved.melody.frame_period == FP and np.allclose(saved.melody.f0, out.melody.f0)
    assert saved.reference_path == out.reference_path


def test_stage_picks_female_voice_for_high_singer(tmp_path):
    out = AnalyseStage(FakeTracker(hz=320.0), fake_saver).analyse(vocal(SPANS, 42), tmp_path)
    assert out.guide_voice is GuideVoice.FEMALE


def test_stage_rejects_songs_without_singing(tmp_path):
    with pytest.raises(AnalysisError) as err:
        AnalyseStage(FakeTracker(), fake_saver).analyse(vocal([(1.0, 2.0)], 10), tmp_path)
    assert "singing" in err.value.user_message


def test_stage_rejects_unpitched_vocals(tmp_path):
    with pytest.raises(AnalysisError) as err:
        AnalyseStage(FakeTracker(unvoiced=[(0, 42)]), fake_saver).analyse(vocal(SPANS, 42), tmp_path)
    assert "tune" in err.value.user_message


def test_load_analysis_on_missing_files_asks_to_prepare_again(tmp_path):
    with pytest.raises(AnalysisError) as err:
        load_analysis(tmp_path)
    assert "again" in err.value.user_message


# -- WORLD tracker ---------------------------------------------------------


def test_world_tracker_without_pyworld_raises_friendly_error(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "pyworld", None)
    with pytest.raises(AnalysisError):
        WorldPitchTracker().track(vocal(SPANS, 42))


def test_world_tracker_feeds_16k_mono_and_wraps_result(monkeypatch):
    import sys
    import types

    calls = {}
    fake = types.ModuleType("pyworld")

    def dio(x, fs, f0_floor, f0_ceil, frame_period):
        calls["dio"] = (x.dtype, x.ndim, x.size, fs, frame_period)
        n = int(x.size / fs * 1000 / frame_period) + 1
        return np.full(n, 200.0), np.arange(n) * frame_period / 1000

    fake.dio = dio
    fake.stonemask = lambda x, f0, t, fs: f0 * 1.01
    monkeypatch.setitem(sys.modules, "pyworld", fake)

    melody = WorldPitchTracker().track(vocal(SPANS, 2))
    dtype, ndim, size, fs, period = calls["dio"]
    assert (dtype, ndim, fs, period) == (np.float64, 1, 16000, 10.0) and size == 32000
    assert melody.frame_period == 0.01 and melody.median_pitch() == pytest.approx(202.0)
