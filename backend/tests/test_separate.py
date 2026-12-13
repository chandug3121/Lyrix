import subprocess
import sys

import numpy as np
import pytest

from lyrix.domain.errors import SeparationError
from lyrix.domain.values import AudioClip
from lyrix.engines.separator import (
    CentreCancelSeparator,
    DemucsSeparator,
    FallbackSeparator,
    Separation,
    Separator,
    default_separator,
    lowpass,
)
from lyrix.stages.separate import INSTRUMENTAL_FILE, VOCALS_FILE, SeparateStage

SR = 8000


def tone(freq, seconds=2.0, amp=0.3, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def band_rms(x, sr, lo, hi):
    spec = np.abs(np.fft.rfft(x))
    f = np.fft.rfftfreq(x.size, 1 / sr)
    return float(np.sqrt(np.mean(spec[(f >= lo) & (f <= hi)] ** 2)))


def song():
    vocal = tone(1000)  # centred
    guitar = tone(500)  # hard left
    bass = tone(60)  # centred
    left, right = vocal + guitar + bass, vocal + bass
    return AudioClip(np.stack([left, right], axis=1), SR), vocal


def fake_saver(clip, path):
    path.write_bytes(b"wav")
    return path


# -- helpers ---------------------------------------------------------------


def test_lowpass_keeps_lows_and_drops_highs():
    x = tone(60) + tone(2000)
    y = lowpass(x, 160, SR)
    assert band_rms(y, SR, 50, 70) > 0.9 * band_rms(x, SR, 50, 70)
    assert band_rms(y, SR, 1900, 2100) < 0.01 * band_rms(x, SR, 1900, 2100)


# -- centre-cancel ---------------------------------------------------------


def test_centre_cancel_removes_the_centred_vocal_but_keeps_bass_and_sides():
    clip, vocal = song()
    vocals, inst = CentreCancelSeparator().separate(clip)
    assert vocals.frames == inst.frames == clip.frames and vocals.channels == inst.channels == 2
    left = inst.samples[:, 0]
    assert band_rms(left, SR, 990, 1010) < 0.01 * band_rms(clip.samples[:, 0], SR, 990, 1010)
    assert band_rms(left, SR, 490, 510) > 0.3 * band_rms(clip.samples[:, 0], SR, 490, 510)
    assert band_rms(left, SR, 55, 65) > 0.3 * band_rms(clip.samples[:, 0], SR, 55, 65)
    assert np.corrcoef(vocals.samples[:, 0], vocal)[0, 1] > 0.8


def test_centre_cancel_refuses_mono_songs():
    mono = AudioClip(np.repeat(tone(440)[:, None], 2, axis=1), SR)
    with pytest.raises(SeparationError) as err:
        CentreCancelSeparator().separate(mono)
    assert "mono" in err.value.user_message
    with pytest.raises(SeparationError):
        CentreCancelSeparator().separate(AudioClip(tone(440), SR))


# -- Demucs ----------------------------------------------------------------


class FakeModel:
    samplerate = 2 * SR  # forces a resample both ways
    audio_channels = 2
    sources = ["drums", "bass", "other", "vocals"]

    def eval(self):
        return self


class StemDemucs(DemucsSeparator):
    """Demucs with the model swapped for fixed per-source gains."""

    def __init__(self, error=None):
        super().__init__(device="cpu")
        self._model = FakeModel()
        self.error = error
        self.seen = None

    def _run_model(self, model, mix):
        if self.error:
            raise self.error
        self.seen = mix
        gains = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        return gains[:, None, None] * mix[None]


def test_demucs_module_does_not_import_torch():
    code = "import sys, lyrix.engines.separator, lyrix.engines.pitch, lyrix.stages.analyse; " \
           "print(any(m in sys.modules for m in ('torch', 'demucs', 'pyworld')))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_demucs_splits_stems_and_denormalises():
    clip, _ = song()
    sep = StemDemucs()
    sep._model.samplerate = SR
    vocals, inst = sep.separate(clip)
    assert abs(float(sep.seen.mean())) < 1e-3 and abs(float(sep.seen.mean(axis=0).std()) - 1) < 1e-3  # normalised by the mono mix, as Demucs expects
    # Vocals stem = 0.4 x mix; instrumental = the other three stems.
    assert np.allclose(vocals.samples, 0.4 * clip.samples, atol=1e-3)
    assert np.allclose(vocals.samples + inst.samples, clip.samples, atol=1e-3)


def test_demucs_resamples_to_model_rate_and_back():
    clip, _ = song()
    sep = StemDemucs()  # model runs at 2x the song's rate
    vocals, inst = sep.separate(clip)
    assert sep.seen.shape == (2, clip.frames * 2)  # (channels, frames) at the model rate
    assert vocals.frames == inst.frames == clip.frames and vocals.sr == inst.sr == clip.sr
    assert np.corrcoef(vocals.samples[:, 0], clip.samples[:, 0])[0, 1] > 0.99


def test_demucs_handles_mono_input():
    mono = AudioClip(tone(300), SR)
    sep = StemDemucs()
    vocals, inst = sep.separate(mono)
    assert sep.seen.shape[0] == 2 and vocals.channels == inst.channels == 1


def test_demucs_failure_becomes_separation_error():
    clip, _ = song()
    with pytest.raises(SeparationError):
        StemDemucs(error=RuntimeError("CUDA out of memory")).separate(clip)


def test_demucs_without_the_library_raises_friendly_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "demucs", None)
    monkeypatch.setitem(sys.modules, "demucs.pretrained", None)
    assert DemucsSeparator.available() is False
    with pytest.raises(SeparationError) as err:
        DemucsSeparator("cpu").separate(song()[0])
    assert "set up" in err.value.user_message


def test_demucs_loads_model_once(monkeypatch):
    calls = []

    class Pretrained:
        @staticmethod
        def get_model(name):
            calls.append(name)
            return FakeModel()

    monkeypatch.setitem(sys.modules, "demucs", type(sys)("demucs"))
    monkeypatch.setitem(sys.modules, "demucs.pretrained", Pretrained)
    sep = DemucsSeparator("cpu", model_name="htdemucs_ft")
    assert sep.load() is sep.load()
    assert calls == ["htdemucs_ft"]


# -- fallback --------------------------------------------------------------


class Broken(Separator):
    name = "broken"

    def separate(self, clip):
        raise SeparationError("nope")


def test_fallback_uses_centre_cancel_when_primary_fails():
    clip, _ = song()
    sep = FallbackSeparator(Broken(), CentreCancelSeparator())
    vocals, inst = sep.separate(clip)
    assert sep.last_used == sep.name == "centre-cancel"
    assert vocals.frames == clip.frames


def test_fallback_prefers_primary():
    sep = FallbackSeparator(StemDemucs(), Broken())
    sep.separate(song()[0])
    assert sep.last_used == "demucs"


def test_default_separator_is_demucs_with_fallback():
    sep = default_separator("cpu")
    assert isinstance(sep.primary, DemucsSeparator) and isinstance(sep.fallback, CentreCancelSeparator)


# -- stage -----------------------------------------------------------------


class Fixed(Separator):
    name = "fixed"

    def __init__(self, vocals, inst):
        self.result = Separation(vocals, inst)

    def separate(self, clip):
        return self.result


def test_stage_saves_both_stems_and_reports(tmp_path):
    clip, _ = song()
    seen = []
    out = SeparateStage(CentreCancelSeparator(), fake_saver).separate(clip, tmp_path / "s1", seen.append)
    assert out.vocals_path == tmp_path / "s1" / VOCALS_FILE and out.vocals_path.exists()
    assert out.instrumental_path == tmp_path / "s1" / INSTRUMENTAL_FILE and out.instrumental_path.exists()
    assert out.engine == "centre-cancel"
    assert seen[0] == 0 and seen[-1] == 100 and seen == sorted(seen)


def test_stage_rejects_silent_vocals(tmp_path):
    clip, _ = song()
    silent = AudioClip(np.zeros_like(clip.samples), SR)
    with pytest.raises(SeparationError) as err:
        SeparateStage(Fixed(silent, clip), fake_saver).separate(clip, tmp_path)
    assert "singer" in err.value.user_message


def test_stage_rejects_wrong_length_stems(tmp_path):
    clip, _ = song()
    short = clip.slice(0, 1)
    with pytest.raises(SeparationError):
        SeparateStage(Fixed(short, short), fake_saver).separate(clip, tmp_path)
