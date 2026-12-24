import shutil
import subprocess

import numpy as np
import pytest

from lyrix.config import Settings
from lyrix.domain.errors import MixError
from lyrix.domain.values import AudioClip
from lyrix.jobs.pipeline import Job, JobContext, JobKind
from lyrix.stages.convert import NEW_VOCALS_FILE
from lyrix.stages.mix import (
    PARODY_FILE,
    PEAK_TARGET,
    MixStage,
    Reverb,
    active_rms,
    fft_convolve,
    fit_to,
    parody_tags,
)
from lyrix.stages.separate import INSTRUMENTAL_FILE, VOCALS_FILE

SR = 8000


def tone(seconds, amp, hz=220.0, sr=SR, on=None, channels=2):
    t = np.arange(int(seconds * sr)) / sr
    x = amp * np.sin(2 * np.pi * hz * t)
    if on is not None:
        x = np.where((t >= on[0]) & (t < on[1]), x, 0.0)
    return AudioClip(np.repeat(x[:, None], channels, axis=1).astype(np.float32), sr)


class Saver:
    def __init__(self):
        self.calls = []

    def __call__(self, clip, path, tags):
        self.calls.append((clip, path, tags))
        path.write_bytes(b"mp3")
        return path


def dry_stage(saver=None):
    return MixStage(saver=saver or Saver(), reverb=Reverb(wet=0.0))


def test_active_rms_ignores_silence_between_lines():
    sung = tone(4.0, 0.5, on=(1.0, 2.0))
    assert active_rms(sung.samples, SR) == pytest.approx(0.5 / np.sqrt(2), rel=0.05)
    assert active_rms(np.zeros((SR, 2)), SR) == 0.0
    assert active_rms(np.zeros((0, 2)), SR) == 0.0


def test_fit_to_resamples_upmixes_and_pads_or_trims():
    mono = AudioClip(np.ones(SR // 2, dtype=np.float32), SR // 2)  # 1 s at 4 kHz
    out = fit_to(mono, SR, 2, int(1.5 * SR))
    assert out.shape == (int(1.5 * SR), 2)
    assert np.allclose(out[: SR - 2], 1.0) and np.all(out[SR + 1 :] == 0)
    assert fit_to(tone(3.0, 0.1), SR, 2, SR).shape == (SR, 2)


def test_fft_convolve_matches_numpy_convolve():
    rng = np.random.default_rng(0)
    x, h = rng.standard_normal(5000), rng.standard_normal(300)
    assert np.allclose(fft_convolve(x, h, block=512), np.convolve(x, h)[: x.size], atol=1e-4)


def test_reverb_keeps_length_adds_a_tail_and_is_repeatable():
    x = np.zeros((SR, 2), dtype=np.float32)
    x[100] = 1.0
    verb = Reverb(wet=0.3)
    y = verb.apply(x, SR)
    assert y.shape == x.shape
    assert np.abs(y[int(0.03 * SR) : int(0.3 * SR)]).max() > 0  # tail after the pre-delay
    assert np.array_equal(y, verb.apply(x, SR))
    assert not np.allclose(y[:, 0], y[:, 1])  # a little width
    assert Reverb(wet=0.0).apply(x, SR) is x


def test_loudness_matches_original_vocal_and_adds_user_gain(tmp_path):
    inst = tone(4.0, 0.0)
    orig = tone(4.0, 0.4, on=(0.5, 3.5))
    new = tone(4.0, 0.1, on=(1.0, 2.0))
    saver = Saver()
    result = MixStage(saver=saver, reverb=Reverb(wet=0.0)).mix(new, inst, orig, tmp_path, "Song", vocal_gain_db=0.0)
    assert result.vocal_gain_db == pytest.approx(12.04, abs=0.1)  # 0.1 -> 0.4
    louder = dry_stage().mix(new, tone(4.0, 0.3, hz=90), orig, tmp_path, vocal_gain_db=6.0)
    assert louder.vocal_gain_db == pytest.approx(18.04, abs=0.1)


def test_loudness_match_is_capped(tmp_path):
    result = dry_stage().mix(tone(2.0, 0.001), tone(2.0, 0.2, hz=90), tone(2.0, 0.9), tmp_path)
    assert result.vocal_gain_db == 12.0


def test_mix_normalises_peak_tags_and_saves_mp3(tmp_path):
    saver = Saver()
    progress = []
    stage = MixStage(saver=saver)
    result = stage.mix(
        AudioClip(tone(3.0, 0.5, hz=300).samples[:, 0], SR),  # mono vocal
        tone(3.0, 0.8, hz=110),
        tone(3.0, 0.5),
        tmp_path / "job",
        title="  Naa   Paata ",
        report=progress.append,
    )
    assert result.path == tmp_path / "job" / PARODY_FILE
    assert result.clip.channels == 2 and result.clip.frames == 3 * SR
    assert float(np.abs(result.clip.samples).max()) == pytest.approx(PEAK_TARGET, rel=1e-4)
    clip, path, tags = saver.calls[0]
    assert tags["title"] == "Naa Paata (AI parody)"
    assert "AI parody" in tags["comment"] and tags["ai_generated"] == "true"
    assert progress[0] == 0 and progress[-1] == 100 and progress == sorted(progress)


def test_silent_vocal_or_empty_instrumental_fail_with_friendly_message(tmp_path):
    with pytest.raises(MixError, match="silent"):
        dry_stage().mix(tone(2.0, 0.0), tone(2.0, 0.3), tone(2.0, 0.3), tmp_path)
    with pytest.raises(MixError) as exc:
        dry_stage().mix(tone(2.0, 0.3), AudioClip(np.zeros((0, 2)), SR), tone(2.0, 0.3), tmp_path)
    assert exc.value.user_message == "This song needs preparing again."


def test_vocal_gain_out_of_range_is_rejected(tmp_path):
    with pytest.raises(MixError) as exc:
        dry_stage().mix(tone(1.0, 0.3), tone(1.0, 0.3), tone(1.0, 0.3), tmp_path, vocal_gain_db=40)
    assert "between -24 and 24" in exc.value.user_message


def test_parody_tags_default_title():
    assert parody_tags("   ")["title"] == "LyriX parody (AI parody)"


def test_run_reads_job_and_song_folders(tmp_path):
    song_dir, job_dir = tmp_path / "songs" / "s1", tmp_path / "parodies" / "p1"
    clips = {
        job_dir / NEW_VOCALS_FILE: tone(2.0, 0.2, hz=300, channels=1),
        song_dir / INSTRUMENTAL_FILE: tone(2.0, 0.3, hz=110),
        song_dir / VOCALS_FILE: tone(2.0, 0.2),
    }
    job = Job(JobKind.PARODY, "p1", {"title": "Paata", "vocal_gain_db": 3})
    ctx = JobContext(job, job_dir, Settings(data_dir=tmp_path), song_dir=song_dir, loader=lambda p: clips[p])
    saver = Saver()
    result = MixStage(saver=saver).run(ctx)
    assert result.vocal_gain_db == pytest.approx(3.0, abs=0.1)
    assert saver.calls[0][2]["title"] == "Paata (AI parody)"
    assert ctx.meta["output_path"] == str(job_dir / PARODY_FILE)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_the_ai_parody_label_is_really_in_the_mp3(tmp_path):
    clip = tone(1.0, 0.3)
    path = clip.save(tmp_path / "parody.mp3", tags=parody_tags("Naa Paata"))
    dump = [shutil.which("ffmpeg"), "-v", "error", "-i", str(path), "-f", "ffmetadata", "-"]
    text = subprocess.run(dump, capture_output=True, check=True).stdout.decode("utf-8")
    assert "title=Naa Paata (AI parody)" in text
    assert "ai_generated=true" in text and "AI parody: new lyrics" in text
