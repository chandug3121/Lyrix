import sys
import types

import numpy as np
import pytest

from lyrix.domain.errors import TtsError
from lyrix.domain.values import AudioClip
from lyrix.engines.retune import (
    WorldRetuner,
    fill_unvoiced,
    resample_f0,
    smooth,
    stretch_frames,
    trim_silence,
)

SR = 16000
FP = 0.01


def speech(seconds=0.8, sr=SR, hz=150.0, lead=0.2, unvoiced=None):
    """Harmonic 'speech' with silence before and after; optional noisy (unvoiced) span."""
    t = np.arange(int(seconds * sr)) / sr
    x = sum(0.3 / h * np.sin(2 * np.pi * hz * h * t) for h in range(1, 4))
    if unvoiced:
        a, b = (int(v * sr) for v in unvoiced)
        x[a:b] = np.random.default_rng(0).normal(0, 0.1, b - a)
    pad = np.zeros(int(lead * sr))
    return AudioClip(np.concatenate([pad, x, pad]).astype(np.float32), sr)


def make_world(noise_threshold=0.25):
    """Fake pyworld: voiced where the frame is tonal, sine synthesis on the given f0."""
    w = types.SimpleNamespace(seen={})

    def dio(x, fs, frame_period):
        h = int(fs * frame_period / 1000)
        n = x.size // h + 1
        f0 = np.zeros(n)
        for i in range(n):
            seg = x[i * h : (i + 1) * h]
            if seg.size and np.sqrt(np.mean(seg**2)) > 1e-3:
                # crude tonality: noisy frames flip sign much more often
                zc = np.mean(np.abs(np.diff(np.sign(seg)))) / 2
                f0[i] = 150.0 if zc < noise_threshold else 0.0
        return f0, np.arange(n) * frame_period / 1000

    def synthesize(f0, sp, ap, fs, frame_period):
        w.seen.update(f0=f0, sp=sp, ap=ap, fs=fs, fp=frame_period)
        h = int(fs * frame_period / 1000)
        inst = np.repeat(f0, h)
        phase = 2 * np.pi * np.cumsum(inst) / fs
        return np.where(inst > 0, 0.5 * np.sin(phase), 0.0)

    w.dio = dio
    w.stonemask = lambda x, f0, t, fs: f0
    w.cheaptrick = lambda x, f0, t, fs: np.ones((f0.size, 33))
    w.d4c = lambda x, f0, t, fs: np.zeros((f0.size, 33))
    w.synthesize = synthesize
    return w


def zc_pitch(x, sr):
    x = x[np.abs(x) > 0]
    return np.sum(np.diff(np.sign(x)) > 0) / (x.size / sr)


# -- helpers ----------------------------------------------------------------


def test_trim_silence_removes_quiet_ends():
    clip = speech(lead=0.3)
    trimmed = trim_silence(clip.samples[:, 0], SR)
    assert abs(trimmed.size / SR - 0.8) < 0.02


def test_stretch_frames_hits_exact_length_and_keeps_ends():
    m = np.arange(10, dtype=float)[:, None] * np.ones((1, 3))
    out = stretch_frames(m, 25)
    assert out.shape == (25, 3) and out[0, 0] == 0 and out[-1, 0] == 9
    assert stretch_frames(m[:1], 4).shape == (4, 3)


def test_fill_unvoiced_bridges_gaps_and_holds_ends():
    f0 = np.array([0, 200, 0, 0, 260, 0], dtype=float)
    assert np.allclose(fill_unvoiced(f0), [200, 200, 220, 240, 260, 260])
    assert np.all(fill_unvoiced(np.zeros(4)) == 0)


def test_smooth_is_gentle_and_keeps_steady_notes():
    f0 = np.full(20, 300.0)
    assert np.allclose(smooth(f0), 300.0)
    jumpy = np.array([200.0, 400.0] * 10)
    assert np.ptp(smooth(jumpy)) < np.ptp(jumpy)


def test_resample_f0_regrids_frame_period():
    f0 = np.array([100.0, 0.0, 300.0, 400.0])
    assert np.allclose(resample_f0(f0, 0.02, 0.01), [100, 100, 0, 0, 300, 300, 400, 400])
    assert np.allclose(resample_f0(f0, 0.01, 0.02), [100, 300])
    assert resample_f0(f0, 0.01, 0.01) is not None and np.allclose(resample_f0(f0, 0.01, 0.01), f0)


# -- retuner with a fake WORLD --------------------------------------------


def test_sing_fills_phrase_exactly_and_follows_melody():
    world = make_world()
    r = WorldRetuner(sr=SR, world_module=world)
    target = np.full(150, 330.0)  # 1.5 s at 330 Hz, speech is 0.8 s at 150 Hz
    out = r.sing(speech(), target)
    assert out.sr == SR and out.channels == 1
    assert out.frames == int(1.5 * SR)
    assert world.seen["f0"].size == 150 and world.seen["sp"].shape == (150, 33)
    assert abs(zc_pitch(out.samples[:, 0], SR) - 330) < 10
    assert np.max(np.abs(out.samples)) == pytest.approx(0.8, abs=1e-3)


def test_sing_bridges_melody_gaps_and_keeps_consonants_unvoiced():
    world = make_world()
    r = WorldRetuner(sr=SR, world_module=world)
    target = np.full(100, 250.0)
    target[70:80] = 0.0  # singer breath inside the line
    r.sing(speech(seconds=1.0, unvoiced=(0.2, 0.35)), target)
    f0 = world.seen["f0"]
    # A gap in the melody does not silence voiced speech ...
    assert np.allclose(f0[70:80], 250.0)
    # ... and the noisy (unvoiced) speech span stays unvoiced after stretching.
    assert np.all(f0[23:33] == 0) and np.allclose(f0[f0 > 0], 250.0)


def test_sing_accepts_other_frame_periods_and_semitone_shift():
    world = make_world()
    r = WorldRetuner(sr=SR, world_module=world)
    out = r.sing(speech(), np.full(50, 220.0), frame_period=0.02, semitones=12)
    assert out.frames == SR  # 50 x 20 ms = 1 s
    assert np.allclose(world.seen["f0"][world.seen["f0"] > 0], 440.0)


def test_sing_uses_speech_pitch_when_singer_is_silent():
    world = make_world()
    WorldRetuner(sr=SR, world_module=world).sing(speech(), np.zeros(80))
    voiced = world.seen["f0"][world.seen["f0"] > 0]
    assert voiced.size and np.allclose(voiced, 150.0)


def test_sing_returns_silence_for_empty_speech_or_tiny_span():
    r = WorldRetuner(sr=SR, world_module=make_world())
    out = r.sing(AudioClip(np.zeros(SR), SR), np.full(30, 200.0))
    assert out.frames == int(0.3 * SR) and not np.any(out.samples)
    assert r.sing(speech(), np.full(1, 200.0)).frames == int(0.01 * SR)


def test_sing_wraps_world_errors():
    world = make_world()
    world.synthesize = lambda *a: (_ for _ in ()).throw(RuntimeError("boom"))
    with pytest.raises(TtsError):
        WorldRetuner(sr=SR, world_module=world).sing(speech(), np.full(50, 200.0))


def test_retuner_without_pyworld_raises_friendly_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyworld", None)
    with pytest.raises(TtsError) as err:
        WorldRetuner(sr=SR).sing(speech(), np.full(50, 200.0))
    assert "isn't set up" in err.value.user_message


# -- real WORLD, when installed (skipped on plain CPU test machines) -------


def test_real_world_retunes_to_target_pitch():
    pyworld = pytest.importorskip("pyworld")
    r = WorldRetuner(sr=SR, world_module=pyworld)
    out = r.sing(speech(seconds=1.0, hz=140.0), np.full(120, 280.0))
    assert out.frames == int(1.2 * SR)
    x = out.samples[:, 0].astype(np.float64)
    f0, t = pyworld.dio(x, SR, frame_period=10.0)
    f0 = pyworld.stonemask(x, f0, t, SR)
    assert abs(float(np.median(f0[f0 > 0])) - 280.0) < 15
