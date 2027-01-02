import shutil

import numpy as np
import pytest

from lyrix import audio
from lyrix.domain.errors import AudioError, LyrixError
from lyrix.domain.values import AudioClip

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


class FakeRunner:
    def __init__(self, stdout=b"", error=None):
        self.stdout, self.error, self.calls = stdout, error, []

    def __call__(self, args, stdin=None):
        self.calls.append((args, stdin))
        if self.error:
            raise self.error
        return self.stdout


def wav_bytes(samples, sr=44100, piped=True):
    """A float32 WAV like ffmpeg writes to a pipe (unknown sizes)."""
    samples = np.asarray(samples, dtype=np.float32)
    ch = 1 if samples.ndim == 1 else samples.shape[1]
    data = samples.tobytes()
    size = 0xFFFFFFFF if piped else len(data)
    fmt = (3).to_bytes(2, "little") + ch.to_bytes(2, "little") + sr.to_bytes(4, "little")
    fmt += (sr * ch * 4).to_bytes(4, "little") + (ch * 4).to_bytes(2, "little") + (32).to_bytes(2, "little")
    return (
        b"RIFF" + (0xFFFFFFFF).to_bytes(4, "little") + b"WAVE"
        + b"fmt " + len(fmt).to_bytes(4, "little") + fmt
        + b"LIST" + (3).to_bytes(4, "little") + b"abc\0"  # odd-sized chunk to skip
        + b"data" + size.to_bytes(4, "little") + data
    )


class SeqRunner(FakeRunner):
    def __init__(self, outputs):
        super().__init__()
        self.outputs = list(outputs)

    def __call__(self, args, stdin=None):
        self.calls.append((args, stdin))
        return self.outputs.pop(0)


def test_load_keeps_stereo_as_is(tmp_path):
    src = tmp_path / "song.mp3"
    src.write_bytes(b"x")
    pcm = (np.arange(8, dtype=np.float32) / 10).reshape(4, 2)
    runner = FakeRunner(wav_bytes(pcm, piped=False))
    clip = audio.load_audio(src, sr=22050, channels=2, runner=runner)
    assert clip.sr == 22050 and clip.channels == 2 and clip.frames == 4
    assert np.allclose(clip.samples[1], [0.2, 0.3])
    args = runner.calls[0][0]
    assert args[args.index("-ar") + 1] == "22050" and "-ac" not in args


def test_load_copies_mono_to_both_channels_at_full_level(tmp_path):
    src = tmp_path / "mono.wav"
    src.write_bytes(b"x")
    clip = audio.load_audio(src, runner=FakeRunner(wav_bytes([0.5, -0.5, 0.25])))
    assert clip.channels == 2 and np.allclose(clip.samples[:, 0], clip.samples[:, 1])
    assert np.allclose(clip.samples[:, 0], [0.5, -0.5, 0.25])


def test_load_lets_ffmpeg_downmix_surround(tmp_path):
    src = tmp_path / "film.mkv"
    src.write_bytes(b"x")
    runner = SeqRunner([wav_bytes(np.zeros((4, 6))), wav_bytes(np.ones((4, 2)))])
    clip = audio.load_audio(src, runner=runner)
    assert clip.channels == 2 and clip.samples.min() == 1.0
    second = runner.calls[1][0]
    assert second[second.index("-ac") + 1] == "2"


def test_load_errors_are_friendly(tmp_path):
    with pytest.raises(AudioError):
        audio.load_audio(tmp_path / "missing.wav", runner=FakeRunner())
    src = tmp_path / "a.wav"
    src.write_bytes(b"x")
    with pytest.raises(AudioError) as empty:
        audio.load_audio(src, runner=FakeRunner(wav_bytes(np.zeros(0))))
    assert empty.value.user_message == "That file has no audio in it."
    with pytest.raises(LyrixError) as bad:
        audio.load_audio(src, runner=FakeRunner(error=AudioError("ffmpeg failed: Invalid data")))
    assert "can read" in bad.value.user_message
    with pytest.raises(AudioError) as junk:
        audio.load_audio(src, runner=FakeRunner(b"garbage bytes"))
    assert "can read" in junk.value.user_message


def test_save_builds_mp3_command_with_tags_and_clips(tmp_path):
    runner = FakeRunner()
    clip = AudioClip(np.array([[2.0, -2.0], [0.5, 0.0]]), 44100)
    out = audio.save_audio(clip, tmp_path / "out" / "x.mp3", tags={"comment": "AI parody"}, runner=runner)
    assert out.parent.is_dir()
    args, stdin = runner.calls[0]
    assert "libmp3lame" in args and "comment=AI parody" in args and args[-1] == str(out)
    sent = np.frombuffer(stdin, dtype=np.float32)
    assert sent.max() == 1.0 and sent.min() == -1.0


def test_missing_ffmpeg_has_user_message(monkeypatch):
    monkeypatch.setattr(audio.shutil, "which", lambda name: None)
    with pytest.raises(AudioError) as err:
        audio.find_ffmpeg()
    assert "ffmpeg" in err.value.user_message


@needs_ffmpeg
def test_real_ffmpeg_wav_round_trip_and_resample(tmp_path):
    t = np.arange(16000) / 16000
    tone = AudioClip(0.5 * np.sin(2 * np.pi * 440 * t), 16000)
    path = tone.save(tmp_path / "tone.wav")
    back = AudioClip.load(path)
    assert back.sr == audio.SAMPLE_RATE and back.channels == 2
    assert back.duration == pytest.approx(1.0, abs=0.01)
    assert np.max(np.abs(back.samples)) == pytest.approx(0.5, abs=0.02)


@needs_ffmpeg
def test_real_ffmpeg_keeps_stereo_channels_apart(tmp_path):
    left = np.full(4410, 0.25)
    clip = AudioClip(np.stack([left, -left], axis=1), 44100)
    back = AudioClip.load(clip.save(tmp_path / "lr.wav"))
    assert np.allclose(back.samples[100], [0.25, -0.25], atol=1e-4)
    assert AudioClip.load(tmp_path / "lr.wav", channels=1).channels == 1


@needs_ffmpeg
def test_real_ffmpeg_mp3_and_garbage(tmp_path):
    clip = AudioClip(np.zeros((44100, 2)), 44100)
    mp3 = clip.save(tmp_path / "x.mp3", tags={"title": "test"})
    assert mp3.stat().st_size > 0
    assert AudioClip.load(mp3).duration == pytest.approx(1.0, abs=0.1)
    junk = tmp_path / "junk.mp3"
    junk.write_bytes(b"not audio at all" * 10)
    with pytest.raises(AudioError):
        AudioClip.load(junk)


@pytest.mark.parametrize("piped", [True, False])
def test_wav_duration_reads_the_header(tmp_path, piped):
    path = tmp_path / "a.wav"
    path.write_bytes(wav_bytes(np.zeros((12345, 2)), sr=8000, piped=piped))
    assert audio.wav_duration(path) == 12345 / 8000


@needs_ffmpeg
def test_wav_duration_matches_the_decoded_clip(tmp_path):
    path = AudioClip(np.zeros((44101, 2)), 44100).save(tmp_path / "a.wav")
    assert audio.wav_duration(path) == AudioClip.load(path).duration


@pytest.mark.parametrize("content", [b"", b"RIFFwav", b"RIFF\0\0\0\0WAVE", b"RIFF\0\0\0\0WAVEdata\4\0\0\0abcd"])
def test_wav_duration_of_a_broken_file_is_an_audio_error(tmp_path, content):
    path = tmp_path / "a.wav"
    path.write_bytes(content)
    with pytest.raises(AudioError):
        audio.wav_duration(path)


def test_wav_duration_of_a_missing_file_is_an_audio_error(tmp_path):
    with pytest.raises(AudioError):
        audio.wav_duration(tmp_path / "nope.wav")
