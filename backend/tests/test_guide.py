import json

import numpy as np
import pytest

from lyrix.domain.errors import TtsError
from lyrix.domain.values import AudioClip, GuideVoice, LyricLine, Melody
from lyrix.engines.retune import WorldRetuner
from lyrix.engines.tts import TtsEngine
from lyrix.stages.guide import GUIDE_FILE, GUIDE_META_FILE, GuideStage

SR = 8000
OUT_SR = 16000
FP = 0.01


class FakeTts(TtsEngine):
    name = "fake"

    def __init__(self, fail_on=None):
        self.calls, self.fail_on = [], fail_on

    def speak(self, text, voice):
        self.calls.append((text, voice))
        if text == self.fail_on:
            raise TtsError("service down")
        t = np.arange(int(0.5 * SR)) / SR
        return AudioClip(0.3 * np.sin(2 * np.pi * 150 * t), SR)


class FakeRetuner(WorldRetuner):
    """Sings a constant tone for exactly the requested span and records each call."""

    def __init__(self):
        super().__init__(sr=SR)
        self.calls = []

    def sing(self, speech, f0, frame_period=None, semitones=0.0):
        self.calls.append((speech, np.asarray(f0), frame_period, semitones))
        n = int(round(len(f0) * (frame_period or self.frame_period) * self.sr))
        return AudioClip(np.full(n, 0.5, dtype=np.float32), self.sr)


def melody(hz, seconds=10.0):
    return Melody(np.full(int(seconds / FP), hz, dtype=float), FP)


def saver(clip, path):
    np.save(str(path) + ".npy", clip.samples)
    path.write_bytes(b"wav")
    return path


LINES = [
    LyricLine("మొదటి లైన్", 1.0, 2.5),
    LyricLine("పల్లవి", 3.0, 4.0),
    LyricLine("పల్లవి", 6.0, 7.0),
]


def stage(tts=None, retuner=None, **kw):
    return GuideStage(tts or FakeTts(), retuner or FakeRetuner(), saver=saver, out_sr=OUT_SR, **kw)


def test_guide_places_each_line_in_its_span(tmp_path):
    g = stage().guide(LINES, melody(150.0), 10.0, tmp_path)
    x = g.clip.samples[:, 0]
    assert g.clip.sr == OUT_SR and g.clip.channels == 1 and g.clip.frames == 10 * OUT_SR
    at = lambda s: abs(x[int(s * OUT_SR)])
    for line in LINES:
        assert at((line.start + line.end) / 2) > 0.4
    assert at(0.5) == 0 and at(2.75) == 0 and at(5.0) == 0 and at(8.0) == 0


def test_guide_uses_melody_slice_for_each_line(tmp_path):
    f0 = np.arange(1000, dtype=float) + 100  # distinct value per frame
    retuner = FakeRetuner()
    stage(retuner=retuner, semitones=-2).guide(LINES, Melody(f0, FP), 10.0, tmp_path)
    first = retuner.calls[0]
    assert first[1][0] == f0[100] and first[1].size == 150
    assert first[2] == FP and first[3] == -2


def test_guide_voice_is_picked_from_singer_pitch(tmp_path):
    tts = FakeTts()
    g = stage(tts=tts).guide(LINES[:1], melody(130.0), 10.0, tmp_path)
    assert g.voice is GuideVoice.MALE and tts.calls[0][1] is GuideVoice.MALE
    tts = FakeTts()
    g = stage(tts=tts).guide(LINES[:1], melody(320.0), 10.0, tmp_path / "f")
    assert g.voice is GuideVoice.FEMALE and tts.calls[0][1] is GuideVoice.FEMALE


def test_repeated_lines_are_spoken_once(tmp_path):
    tts, retuner = FakeTts(), FakeRetuner()
    stage(tts=tts, retuner=retuner).guide(LINES, melody(200.0), 10.0, tmp_path)
    assert [c[0] for c in tts.calls] == ["మొదటి లైన్", "పల్లవి"]
    assert len(retuner.calls) == 3 and retuner.calls[1][0] is retuner.calls[2][0]


def test_lines_past_song_end_are_clipped(tmp_path):
    lines = [LyricLine("చివర", 9.5, 12.0), LyricLine("బయట", 11.0, 12.0)]
    g = stage().guide(lines, melody(200.0), 10.0, tmp_path)
    assert g.clip.frames == 10 * OUT_SR
    assert abs(g.clip.samples[int(9.7 * OUT_SR), 0]) > 0.4


def test_overlapping_lines_do_not_clip(tmp_path):
    lines = [LyricLine("ఒకటి", 1.0, 3.0), LyricLine("రెండు", 2.0, 4.0)]
    g = stage().guide(lines, melody(200.0), 5.0, tmp_path)
    assert np.max(np.abs(g.clip.samples)) <= 0.95 + 1e-6


def test_writes_guide_files_and_reports_progress(tmp_path):
    seen = []
    g = stage().guide(LINES, melody(200.0), 10.0, tmp_path, seen.append)
    assert g.path == tmp_path / GUIDE_FILE and g.path.exists()
    meta = json.loads((tmp_path / GUIDE_META_FILE).read_text(encoding="utf-8"))
    assert meta["voice"] == "female" and meta["tts_engine"] == "fake"
    assert meta["lines"][0] == {"text": "మొదటి లైన్", "start": 1.0, "end": 2.5}
    assert seen[0] == 0 and seen[-1] == 100 and seen == sorted(seen)


def test_tts_failure_stops_the_stage_with_friendly_error(tmp_path):
    with pytest.raises(TtsError) as err:
        stage(tts=FakeTts(fail_on="పల్లవి")).guide(LINES, melody(200.0), 10.0, tmp_path)
    assert "Telugu voice engine" in err.value.user_message
    assert not (tmp_path / GUIDE_FILE).exists()


def test_no_lines_is_rejected(tmp_path):
    with pytest.raises(TtsError) as err:
        stage().guide([], melody(200.0), 10.0, tmp_path)
    assert "at least one lyric line" in err.value.user_message


class BarrierTts(TtsEngine):
    """Each call waits until ``parties`` calls are in flight at once, so the
    test only passes if lines really are spoken in parallel."""

    name = "barrier"

    def __init__(self, parties, fail_on=None):
        import threading

        self.barrier = threading.Barrier(parties, timeout=5)
        self.fail_on = fail_on
        self.calls = []

    def speak(self, text, voice):
        self.calls.append(text)
        self.barrier.wait()
        if text == self.fail_on:
            raise TtsError("service down")
        return AudioClip(0.3 * np.ones(SR // 2, dtype=np.float32), SR)


def test_distinct_lines_are_spoken_in_parallel(tmp_path):
    lines = [LyricLine("ఒకటి", 1.0, 2.0), LyricLine("రెండు", 3.0, 4.0), LyricLine("మూడు", 5.0, 6.0), LyricLine("ఒకటి", 7.0, 8.0)]
    tts = BarrierTts(parties=3)
    retuner = FakeRetuner()
    g = stage(tts=tts, retuner=retuner, workers=4).guide(lines, melody(200.0), 10.0, tmp_path)
    assert sorted(tts.calls) == sorted(["ఒకటి", "రెండు", "మూడు"])  # the repeat is spoken once
    assert len(retuner.calls) == 4 and retuner.calls[0][0] is retuner.calls[3][0]
    x = g.clip.samples[:, 0]
    assert all(abs(x[int(t * OUT_SR)]) > 0.4 for t in (1.5, 3.5, 5.5, 7.5))


def test_parallel_failure_stops_the_stage(tmp_path):
    lines = [LyricLine("ఒకటి", 1.0, 2.0), LyricLine("రెండు", 3.0, 4.0)]
    with pytest.raises(TtsError):
        stage(tts=BarrierTts(parties=2, fail_on="రెండు"), workers=2).guide(lines, melody(200.0), 10.0, tmp_path)
    assert not (tmp_path / GUIDE_FILE).exists()


def test_parallel_progress_still_climbs_to_100(tmp_path):
    seen = []
    stage(workers=3).guide(LINES, melody(200.0), 10.0, tmp_path, seen.append)
    assert seen[0] == 0 and seen[-1] == 100 and seen == sorted(seen)
