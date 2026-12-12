import numpy as np
import pytest

from lyrix.config import Settings
from lyrix.domain.errors import FetchError, LyrixError
from lyrix.domain.models import PARODY_STAGES, SONG_STAGES, JobStatus
from lyrix.domain.values import AudioClip, GuideVoice, Melody, Phrase


def test_audio_clip_shapes_and_slice():
    clip = AudioClip(np.zeros(44100 * 2), 44100)
    assert clip.channels == 1 and clip.duration == 2.0
    stereo = AudioClip(np.ones((44100, 2)), 44100)
    assert stereo.mono().channels == 1
    assert stereo.slice(0.25, 0.75).frames == 22050
    with pytest.raises(ValueError):
        AudioClip(np.zeros(10), 0)


def test_phrase_validation():
    assert Phrase(1, 3).length == 2
    with pytest.raises(ValueError):
        Phrase(3, 1)


def test_guide_voice_from_singer_pitch():
    low = Melody(np.array([0, 120, 130, 0, 140.0]), 0.01)
    high = Melody(np.array([280, 300, 0, 320.0]), 0.01)
    silent = Melody(np.zeros(5), 0.01)
    assert GuideVoice.from_melody(low) is GuideVoice.MALE
    assert GuideVoice.from_melody(high) is GuideVoice.FEMALE
    assert GuideVoice.from_melody(silent) is GuideVoice.FEMALE


def test_melody_slice():
    m = Melody(np.arange(100, dtype=float), 0.01)
    assert list(m.slice(0.1, 0.13)) == [10, 11, 12]


def test_job_status_and_stages():
    assert JobStatus.DONE.finished and not JobStatus.RUNNING.finished
    assert [s.value for s in SONG_STAGES + PARODY_STAGES] == [
        "fetch", "separate", "analyse", "align", "guide", "convert", "mix"
    ]


def test_errors_carry_user_messages():
    err = FetchError("yt-dlp: private video", "This YouTube video is private.")
    assert isinstance(err, LyrixError)
    assert err.user_message == "This YouTube video is private."
    assert "private video" in str(err)
    assert FetchError().user_message == "Couldn't get that song."


def test_settings_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("LYRIX_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LYRIX_DEVICE", "cpu")
    s = Settings()
    assert s.device == "cpu"
    assert s.songs_dir == tmp_path / "songs"
    assert s.max_upload_bytes == 50 * 1024 * 1024
    assert s.database_url.endswith("lyrix.db")
