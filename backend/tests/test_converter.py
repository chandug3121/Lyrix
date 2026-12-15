import sys

import numpy as np
import pytest

from lyrix.domain.errors import ConversionError
from lyrix.domain.values import AudioClip
from lyrix.engines.converter import (
    SEEDVC_SR,
    Segment,
    SeedVcConverter,
    SeedVcOptions,
    SegmentConverter,
    VoiceConverter,
    _drain,
    fit_length,
    sung_segments,
)

SR = 16000


def tone(seconds, hz=220.0, sr=SR, amp=0.3):
    t = np.arange(int(seconds * sr)) / sr
    return AudioClip(amp * np.sin(2 * np.pi * hz * t), sr)


def fake_saver(clip, path):
    np.save(str(path) + ".npy", clip.samples)
    path.write_bytes(b"wav")
    return path


class FakeWrapper:
    """Stands in for Seed-VC's SeedVCWrapper; a generator like the real one."""

    def __init__(self):
        self.calls = []

    def convert_voice(self, source, target, **kw):
        self.calls.append((source, target, kw))
        src = np.load(source + ".npy")[:, 0]
        yield (b"mp3", None)
        return 0.5 * src  # "converted" = quieter copy at 44.1 kHz


def seedvc(**kw):
    kw.setdefault("model_factory", FakeWrapper)
    kw.setdefault("saver", fake_saver)
    kw.setdefault("device", "cpu")
    return SeedVcConverter(**kw)


# -- helpers -------------------------------------------------------------


def test_fit_length_pads_and_cuts():
    assert fit_length(np.ones(3), 5).tolist() == [1, 1, 1, 0, 0]
    assert fit_length(np.ones((6, 1)), 4).shape == (4,)


def test_drain_returns_generator_value_or_plain_value():
    def gen():
        yield 1
        return np.array([3.0])

    assert _drain(gen()).tolist() == [3.0]
    assert _drain([1, 2]) == [1, 2]

    def streaming():
        yield (b"a", (44100, np.array([1.0])))
        yield (b"b", (44100, np.array([2.0])))

    assert _drain(streaming()).tolist() == [2.0]


# -- SeedVcConverter: in-process ------------------------------------------


def test_inprocess_converts_at_44k_and_returns_guide_rate_and_length():
    conv = seedvc(options=SeedVcOptions(steps=12, cfg_rate=0.5, semitones=-2))
    guide = tone(2.0)
    out = conv.convert(guide, tone(8.0, 330))
    assert out.sr == SR and out.frames == guide.frames and out.channels == 1
    # quieter copy of the guide came back
    assert np.allclose(np.abs(out.samples).max(), 0.15, atol=0.02)
    (src, tgt, kw), = conv._model.calls
    assert src.endswith("source.wav") and tgt.endswith("reference.wav")
    assert kw["f0_condition"] is True and kw["auto_f0_adjust"] is False
    assert kw["diffusion_steps"] == 12 and kw["inference_cfg_rate"] == 0.5 and kw["pitch_shift"] == -2
    assert kw["stream_output"] is False


def test_inprocess_model_is_loaded_once():
    made = []

    def factory():
        made.append(1)
        return FakeWrapper()

    conv = seedvc(model_factory=factory)
    assert not conv.loaded
    conv.convert(tone(1.0), tone(5.0))
    conv.convert(tone(1.0), tone(5.0))
    assert made == [1] and conv.loaded


def test_reference_is_capped_at_25_seconds():
    saved = {}

    def saver(clip, path):
        saved[path.name] = clip
        return fake_saver(clip, path)

    seedvc(saver=saver).convert(tone(1.0), tone(40.0))
    assert saved["reference.wav"].sr == SEEDVC_SR
    assert saved["reference.wav"].duration == pytest.approx(25.0, abs=0.01)
    assert saved["source.wav"].sr == SEEDVC_SR and saved["source.wav"].channels == 1


@pytest.mark.parametrize("ref", [tone(0.5), AudioClip(np.zeros(SR * 5), SR)])
def test_short_or_silent_reference_is_refused(ref):
    with pytest.raises(ConversionError) as e:
        seedvc().convert(tone(1.0), ref)
    assert "singer" in e.value.user_message


def test_model_load_failure_becomes_conversion_error():
    def boom():
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(ConversionError, match="out of memory"):
        seedvc(model_factory=boom).convert(tone(1.0), tone(5.0))


def test_inference_crash_becomes_conversion_error():
    class Crashy(FakeWrapper):
        def convert_voice(self, *a, **k):
            raise RuntimeError("bad tensor")

    with pytest.raises(ConversionError, match="bad tensor"):
        seedvc(model_factory=Crashy).convert(tone(1.0), tone(5.0))


def test_nan_output_is_refused():
    class Nan(FakeWrapper):
        def convert_voice(self, *a, **k):
            return np.full(100, np.nan)

    with pytest.raises(ConversionError):
        seedvc(model_factory=Nan).convert(tone(1.0), tone(5.0))


def test_missing_checkout_is_friendly(tmp_path):
    conv = SeedVcConverter(repo_dir=tmp_path / "nope", device="cpu", saver=fake_saver)
    with pytest.raises(ConversionError) as e:
        conv.convert(tone(1.0), tone(5.0))
    assert "isn't set up" in e.value.user_message


def test_real_import_path_reports_missing_seedvc(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "seed_vc_wrapper", None)  # import fails
    conv = SeedVcConverter(repo_dir=tmp_path, device="cpu", saver=fake_saver)
    with pytest.raises(ConversionError):
        conv.load()


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        SeedVcConverter(mode="cloud")


# -- SeedVcConverter: subprocess -----------------------------------------


def test_subprocess_runs_inference_script_and_reads_output(tmp_path):
    calls = []

    def runner(args, cwd, timeout):
        calls.append((args, cwd, timeout))
        out_dir = args[args.index("--output") + 1]
        (tmp_path / "marker").write_text(out_dir)
        from pathlib import Path

        (Path(out_dir) / "vc_source_reference_1.0_25_0.7.wav").write_bytes(b"wav")

    def loader(path, sr):
        assert path.name.startswith("vc_") and sr == SEEDVC_SR
        return tone(2.0, sr=SEEDVC_SR, amp=0.2)

    conv = SeedVcConverter(
        repo_dir=tmp_path,
        mode="subprocess",
        python="/venv/bin/python",
        options=SeedVcOptions(steps=8, checkpoint=tmp_path / "m.pth"),
        timeout=99,
        runner=runner,
        saver=fake_saver,
        loader=loader,
    )
    guide = tone(2.0)
    out = conv.convert(guide, tone(6.0))
    assert out.frames == guide.frames and out.sr == SR
    (args, cwd, timeout), = calls
    assert args[:2] == ["/venv/bin/python", "inference.py"] and cwd == tmp_path and timeout == 99
    flag = lambda name: args[args.index(name) + 1]
    assert flag("--f0-condition") == "True" and flag("--diffusion-steps") == "8"
    assert flag("--checkpoint").endswith("m.pth") and "--config" not in args


def test_subprocess_with_no_output_fails(tmp_path):
    conv = SeedVcConverter(repo_dir=tmp_path, mode="subprocess", runner=lambda *a: None, saver=fake_saver)
    with pytest.raises(ConversionError, match="no output"):
        conv.convert(tone(1.0), tone(5.0))


def test_subprocess_load_only_checks_checkout(tmp_path):
    assert SeedVcConverter(repo_dir=tmp_path, mode="subprocess").load() is None
    with pytest.raises(ConversionError):
        SeedVcConverter(repo_dir=None, mode="subprocess").load()


def test_default_runner_reports_failure_and_timeout(tmp_path):
    from lyrix.engines.converter import _run_subprocess

    with pytest.raises(ConversionError, match="exited with 3"):
        _run_subprocess([sys.executable, "-c", "import sys; print('oops', file=sys.stderr); sys.exit(3)"], tmp_path, 30)
    with pytest.raises(ConversionError) as e:
        _run_subprocess([sys.executable, "-c", "import time; time.sleep(5)"], tmp_path, 0.2)
    assert "too long" in e.value.user_message


# -- sung segments ----------------------------------------------------------


def test_segments_pad_merge_and_clip_to_song():
    segs = sung_segments([(1.0, 2.0), (2.3, 3.0), (6.0, 7.0), (9.9, 12.0)], duration=10.0, pad=0.1, join_gap=0.5)
    assert [(round(s.start, 2), round(s.end, 2)) for s in segs] == [(0.9, 3.1), (5.9, 7.1), (9.8, 10.0)]


def test_segments_never_exceed_max_length():
    spans = [(k * 5.0, k * 5.0 + 4.8) for k in range(10)]  # 50 s of near-continuous singing
    segs = sung_segments(spans, duration=60.0, pad=0.15, join_gap=0.6, max_length=12.0)
    assert all(s.length <= 12.0 + 1e-9 for s in segs)
    assert all(b.start >= a.end - 1e-9 for a, b in zip(segs, segs[1:]))  # no overlap
    covered = sum(s.length for s in segs)
    assert covered == pytest.approx(49.95)  # 0 to 45+4.8+0.15, gaps bridged


def test_long_single_span_is_split_evenly():
    segs = sung_segments([(0.0, 70.0)], duration=80.0, pad=0.0, max_length=30.0)
    assert len(segs) == 3 and all(s.length == pytest.approx(70 / 3) for s in segs)


def test_segments_ignore_empty_and_out_of_range_spans():
    assert sung_segments([(3.0, 3.0), (12.0, 14.0)], duration=10.0) == []


# -- SegmentConverter -------------------------------------------------------


class Doubler(VoiceConverter):
    name = "doubler"

    def __init__(self, out_sr=None):
        self.calls, self.out_sr = [], out_sr

    def convert(self, guide, reference):
        self.calls.append(guide.duration)
        x = guide.samples[:, 0] * 2
        if self.out_sr:
            from lyrix.audio import resample

            return AudioClip(resample(x, guide.sr, self.out_sr)[:-5], self.out_sr)
        return AudioClip(x, guide.sr)


def test_segment_converter_only_touches_segments():
    guide = AudioClip(np.full(10 * SR, 0.1, dtype=np.float32), SR)
    inner = Doubler()
    progress = []
    out = SegmentConverter(inner, fade=0.01).convert_segments(
        guide, tone(5.0), [Segment(1.0, 2.0), Segment(5.0, 6.5)], progress.append
    )
    x = out.samples[:, 0]
    assert out.frames == guide.frames
    assert inner.calls == pytest.approx([1.0, 1.5])
    assert x[int(1.5 * SR)] == pytest.approx(0.2) and x[int(5.7 * SR)] == pytest.approx(0.2)
    assert x[int(0.5 * SR)] == 0 and x[int(3.0 * SR)] == 0 and x[int(8.0 * SR)] == 0
    assert abs(x[SR]) < 0.01  # faded in
    assert progress[-1] == pytest.approx(100)


def test_segment_converter_skips_silent_segments_and_fixes_rate():
    guide = AudioClip(np.concatenate([np.zeros(2 * SR), np.full(2 * SR, 0.1)]).astype(np.float32), SR)
    inner = Doubler(out_sr=SEEDVC_SR)
    out = SegmentConverter(inner).convert_segments(guide, tone(5.0), [Segment(0.0, 1.5), Segment(2.0, 4.0)])
    assert inner.calls == pytest.approx([2.0])
    assert out.sr == SR and out.frames == guide.frames
    assert out.samples[int(3 * SR), 0] == pytest.approx(0.2, abs=0.01)


def test_segment_converter_whole_clip_and_name():
    sc = SegmentConverter(Doubler())
    assert sc.name == "doubler"
    out = sc.convert(tone(1.0), tone(5.0))
    assert out.frames == SR
