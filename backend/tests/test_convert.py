import json

import numpy as np
import pytest

from lyrix.domain.errors import ConversionError
from lyrix.domain.values import AudioClip, LyricLine
from lyrix.engines.converter import VoiceConverter
from lyrix.stages.convert import NEW_VOCALS_FILE, ConvertStage, load_guide_lines
from lyrix.stages.guide import GUIDE_META_FILE

SR = 8000


class FakeConverter(VoiceConverter):
    name = "fake-vc"

    def __init__(self, gain=2.0):
        self.calls, self.gain = [], gain

    def convert(self, guide, reference):
        self.calls.append((guide.duration, reference))
        return AudioClip(guide.samples[:, 0] * self.gain, guide.sr)


def saver(clip, path):
    np.save(str(path) + ".npy", clip.samples)
    path.write_bytes(b"wav")
    return path


def guide_clip(seconds=20.0, level=0.2):
    return AudioClip(np.full(int(seconds * SR), level, dtype=np.float32), SR)


REF = AudioClip(np.full(5 * SR, 0.3, dtype=np.float32), SR)
LINES = [LyricLine("ఒకటి", 1.0, 3.0), LyricLine("రెండు", 3.2, 5.0), LyricLine("మూడు", 12.0, 14.0)]


def stage(conv=None, **kw):
    return ConvertStage(conv or FakeConverter(), saver=saver, **kw)


def test_converts_only_the_sung_lines(tmp_path):
    conv = FakeConverter()
    progress = []
    out = stage(conv, pad=0.1, join_gap=0.5).convert(guide_clip(), LINES, REF, tmp_path, progress.append)
    # lines 1 and 2 are joined (0.2 s apart), line 3 on its own
    assert [round(d, 2) for d, _ in conv.calls] == [4.2, 2.2]
    assert all(ref is REF for _, ref in conv.calls)
    x = out.clip.samples[:, 0]
    assert x[int(2 * SR)] == pytest.approx(0.4) and x[int(13 * SR)] == pytest.approx(0.4)
    assert x[int(8 * SR)] == 0 and x[int(18 * SR)] == 0
    assert out.converted_seconds == pytest.approx(6.4)
    assert out.engine == "fake-vc" and out.path == tmp_path / NEW_VOCALS_FILE and out.path.exists()
    assert progress[0] == 0 and progress[-1] == 100 and progress == sorted(progress)


def test_loud_result_is_limited(tmp_path):
    out = stage(FakeConverter(gain=8.0)).convert(guide_clip(), LINES, REF, tmp_path)
    assert np.abs(out.clip.samples).max() == pytest.approx(0.99, abs=1e-4)


def test_lines_outside_song_fail_friendly(tmp_path):
    with pytest.raises(ConversionError) as e:
        stage().convert(guide_clip(5.0), [LyricLine("x", 10.0, 12.0)], REF, tmp_path)
    assert "inside the song" in e.value.user_message


def test_silent_result_fails(tmp_path):
    with pytest.raises(ConversionError):
        stage(FakeConverter(gain=0.0)).convert(guide_clip(), LINES, REF, tmp_path)


def test_converter_errors_propagate(tmp_path):
    class Broken(FakeConverter):
        def convert(self, guide, reference):
            raise ConversionError("gpu died")

    with pytest.raises(ConversionError, match="gpu died"):
        stage(Broken()).convert(guide_clip(), LINES, REF, tmp_path)


def test_load_guide_lines_reads_guide_json(tmp_path):
    (tmp_path / GUIDE_META_FILE).write_text(
        json.dumps({"voice": "male", "lines": [{"text": "ఒకటి", "start": 1, "end": 2.5}]}, ensure_ascii=False),
        encoding="utf-8",
    )
    assert load_guide_lines(tmp_path) == [LyricLine("ఒకటి", 1.0, 2.5)]


def test_load_guide_lines_missing_file(tmp_path):
    with pytest.raises(ConversionError) as e:
        load_guide_lines(tmp_path)
    assert "again" in e.value.user_message
