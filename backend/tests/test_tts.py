import asyncio
import subprocess
import sys

import numpy as np
import pytest

from lyrix.domain.errors import TtsError
from lyrix.domain.values import AudioClip, GuideVoice
from lyrix.engines.tts import EDGE_VOICES, EdgeTts, FallbackTts, MmsTts, TtsEngine, default_tts


def tone(seconds=0.5, sr=24000, amp=0.3):
    t = np.arange(int(seconds * sr)) / sr
    return AudioClip(amp * np.sin(2 * np.pi * 180 * t), sr)


class FakeEdge:
    """Stands in for the edge_tts module; writes bytes the fake loader decodes."""

    def __init__(self, fail_times=0, write=b"mp3"):
        self.calls, self.fail_times, self.write = [], fail_times, write

    def Communicate(self, text, voice):
        fake = self

        class Comm:
            async def save(self, path):
                fake.calls.append((text, voice))
                if len(fake.calls) <= fake.fail_times:
                    raise ConnectionError("service down")
                with open(path, "wb") as f:
                    f.write(fake.write)

        return Comm()


def loader(path, sr):
    assert path.read_bytes() == b"mp3"
    return AudioClip(np.repeat(tone(sr=sr).samples, 2, axis=1), sr)


def test_edge_picks_voice_by_gender_and_returns_mono():
    fake = FakeEdge()
    tts = EdgeTts(loader=loader, edge_tts_module=fake)
    clip = tts.speak("  కొత్త   పాట  ", GuideVoice.MALE)
    assert clip.channels == 1 and clip.frames > 0
    tts.speak("నా పాట", GuideVoice.FEMALE)
    assert fake.calls == [("కొత్త పాట", EDGE_VOICES[GuideVoice.MALE]), ("నా పాట", EDGE_VOICES[GuideVoice.FEMALE])]


def test_edge_retries_then_succeeds():
    fake = FakeEdge(fail_times=1)
    clip = EdgeTts(retries=2, loader=loader, edge_tts_module=fake).speak("పాట", GuideVoice.FEMALE)
    assert clip.frames > 0 and len(fake.calls) == 2


def test_edge_gives_friendly_error_after_retries():
    fake = FakeEdge(fail_times=5)
    with pytest.raises(TtsError) as err:
        EdgeTts(retries=3, loader=loader, edge_tts_module=fake).speak("పాట", GuideVoice.FEMALE)
    assert len(fake.calls) == 3
    assert "Telugu voice engine" in err.value.user_message


def test_edge_rejects_silent_or_empty_output():
    silent = lambda path, sr: AudioClip(np.zeros(1000), sr)
    with pytest.raises(TtsError):
        EdgeTts(retries=1, loader=silent, edge_tts_module=FakeEdge()).speak("పాట", GuideVoice.MALE)
    with pytest.raises(TtsError):
        EdgeTts(retries=1, loader=loader, edge_tts_module=FakeEdge(write=b"")).speak("పాట", GuideVoice.MALE)


def test_empty_line_is_rejected_before_calling_engine():
    fake = FakeEdge()
    with pytest.raises(TtsError) as err:
        EdgeTts(loader=loader, edge_tts_module=fake).speak("   ", GuideVoice.MALE)
    assert fake.calls == [] and "empty" in err.value.user_message


def test_edge_works_inside_a_running_event_loop():
    tts = EdgeTts(loader=loader, edge_tts_module=FakeEdge())

    async def main():
        return tts.speak("పాట", GuideVoice.MALE)

    assert asyncio.run(main()).frames > 0


def test_edge_without_package_raises_tts_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "edge_tts", None)
    with pytest.raises(TtsError):
        EdgeTts(loader=loader).speak("పాట", GuideVoice.MALE)


class FakeTokenizer:
    def __init__(self, is_uroman=False):
        self.is_uroman = is_uroman


class StubMms(MmsTts):
    def __init__(self, wave=None, error=None, is_uroman=False):
        super().__init__()
        self._model, self._tokenizer = object(), FakeTokenizer(is_uroman)
        self.wave = tone(sr=16000).samples[:, 0] if wave is None else wave
        self.error, self.seen = error, []

    def _romanize(self, text):
        return "roman:" + text

    def _synthesize(self, model, tokenizer, text):
        self.seen.append(text)
        if self.error:
            raise self.error
        return self.wave[None, :][0], 16000


def test_mms_returns_mono_clip_at_model_rate():
    tts = StubMms()
    clip = tts.speak("పాట", GuideVoice.MALE)
    assert clip.sr == 16000 and clip.channels == 1 and tts.seen == ["పాట"]


def test_mms_romanizes_when_tokenizer_needs_it():
    tts = StubMms(is_uroman=True)
    tts.speak("పాట", GuideVoice.FEMALE)
    assert tts.seen == ["roman:పాట"]


def test_mms_wraps_model_errors():
    with pytest.raises(TtsError):
        StubMms(error=RuntimeError("CUDA OOM")).speak("పాట", GuideVoice.MALE)
    with pytest.raises(TtsError):
        StubMms(wave=np.zeros(800)).speak("పాట", GuideVoice.MALE)


def test_mms_without_transformers_raises_tts_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(TtsError):
        MmsTts().speak("పాట", GuideVoice.MALE)


class Scripted(TtsEngine):
    def __init__(self, name, fail=False):
        self.name, self.fail, self.calls = name, fail, 0

    def speak(self, text, voice):
        self.calls += 1
        if self.fail:
            raise TtsError(f"{self.name} down")
        return tone()


def test_fallback_uses_primary_when_it_works():
    a, b = Scripted("edge"), Scripted("mms")
    tts = FallbackTts(a, b)
    tts.speak("పాట", GuideVoice.MALE)
    assert (a.calls, b.calls, tts.name) == (1, 0, "edge")


def test_fallback_switches_on_failure_and_reports_it():
    a, b = Scripted("edge", fail=True), Scripted("mms")
    tts = FallbackTts(a, b)
    tts.speak("పాట", GuideVoice.MALE)
    assert (a.calls, b.calls, tts.name) == (1, 1, "mms")


def test_fallback_raises_when_both_fail():
    with pytest.raises(TtsError):
        FallbackTts(Scripted("edge", True), Scripted("mms", True)).speak("పాట", GuideVoice.MALE)


def test_fallback_does_not_retry_empty_lines():
    a, b = Scripted("edge"), Scripted("mms")
    with pytest.raises(TtsError):
        FallbackTts(a, b).speak(" ", GuideVoice.MALE)
    assert a.calls == b.calls == 0


def test_default_tts_order_follows_setting():
    assert (default_tts("edge").primary.name, default_tts("edge").fallback.name) == ("edge", "mms")
    assert default_tts("mms").primary.name == "mms"


def test_tts_modules_do_not_import_heavy_libraries():
    code = "import sys, lyrix.engines.tts, lyrix.engines.retune, lyrix.stages.guide; " \
           "print(any(m in sys.modules for m in ('torch', 'transformers', 'edge_tts', 'pyworld')))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_mms_loads_once_when_called_from_many_threads(monkeypatch):
    import threading
    import time

    from lyrix.engines.tts import MmsTts

    tts = MmsTts()
    loads = []

    def slow_load():
        loads.append(1)
        time.sleep(0.05)
        tts._model, tts._tokenizer = object(), object()
        return tts._model, tts._tokenizer

    monkeypatch.setattr(tts, "_load", lambda: (tts._model, tts._tokenizer) if tts._model else slow_load())
    threads = [threading.Thread(target=tts.load) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(loads) == 1
