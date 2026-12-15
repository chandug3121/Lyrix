import pytest

from lyrix.config import Settings
from lyrix.domain.errors import ConversionError
from lyrix.engines.converter import SeedVcConverter, VoiceConverter
from lyrix.engines.registry import ModelRegistry, build_converter, build_separator
from lyrix.engines.separator import CentreCancelSeparator, DemucsSeparator, FallbackSeparator, Separator


class LoadCounter:
    def __init__(self, fail=None):
        self.loads, self.fail = 0, fail

    def load(self):
        self.loads += 1
        if self.fail:
            raise self.fail


class FakeSep(Separator, LoadCounter):
    name = "fake-sep"

    def __init__(self, fail=None):
        LoadCounter.__init__(self, fail)

    def separate(self, clip):
        raise NotImplementedError


class FakeConv(VoiceConverter, LoadCounter):
    name = "fake-conv"

    def __init__(self, fail=None):
        LoadCounter.__init__(self, fail)

    def convert(self, guide, reference):
        return guide


def settings(**kw):
    return Settings(_env_file=None, **kw)


def test_engines_are_built_once_and_shared():
    built = []

    def sep_factory(s):
        built.append("sep")
        return FakeSep()

    reg = ModelRegistry(settings(), sep_factory, lambda s: FakeConv())
    assert reg.separator is reg.separator
    assert reg.converter is reg.converter
    assert built == ["sep"]


def test_warm_up_loads_every_model():
    sep, conv = FakeSep(), FakeConv()
    report = ModelRegistry(settings(), lambda s: sep, lambda s: conv).warm_up()
    assert report.ok and report.loaded == ["separator", "converter"]
    assert sep.loads == 1 and conv.loads == 1


def test_warm_up_reports_failures_without_raising():
    conv = FakeConv(fail=ConversionError("seed-vc checkout not found"))
    sep = FakeSep(fail=RuntimeError("hub download failed"))
    report = ModelRegistry(settings(), lambda s: sep, lambda s: conv).warm_up()
    assert not report.ok and report.loaded == []
    assert "checkout" in report.failed["converter"] and "hub" in report.failed["separator"]


def test_warm_up_loads_demucs_inside_fallback(monkeypatch):
    demucs = DemucsSeparator(device="cpu")
    monkeypatch.setattr(DemucsSeparator, "available", staticmethod(lambda: True))
    monkeypatch.setattr(demucs, "load", lambda: setattr(demucs, "_model", object()))
    reg = ModelRegistry(
        settings(), lambda s: FallbackSeparator(demucs, CentreCancelSeparator()), lambda s: FakeConv()
    )
    assert reg.warm_up().ok and demucs._model is not None


def test_warm_up_notes_missing_demucs(monkeypatch):
    monkeypatch.setattr(DemucsSeparator, "available", staticmethod(lambda: False))
    report = ModelRegistry(settings(device="cpu"), build_separator, lambda s: FakeConv()).warm_up()
    assert report.failed == {"separator": "demucs is not installed"} and report.loaded == ["converter"]


def test_engine_without_load_counts_as_loaded():
    report = ModelRegistry(settings(), lambda s: CentreCancelSeparator(), lambda s: FakeConv()).warm_up()
    assert report.loaded == ["separator", "converter"]


def test_default_factories_follow_settings(tmp_path):
    s = settings(device="cpu", seedvc_steps=10, seedvc_dir=tmp_path, seedvc_mode="subprocess", seedvc_python="py3")
    sep = build_separator(s)
    assert isinstance(sep, FallbackSeparator) and sep.primary.device == "cpu"
    conv = build_converter(s)
    assert isinstance(conv, SeedVcConverter)
    assert conv.mode == "subprocess" and conv.repo_dir == tmp_path and conv.python == "py3"
    assert conv.options.steps == 10 and conv.device == "cpu"


def test_settings_read_seedvc_env(monkeypatch, tmp_path):
    monkeypatch.setenv("LYRIX_SEEDVC_DIR", str(tmp_path))
    monkeypatch.setenv("LYRIX_SEEDVC_MODE", "subprocess")
    s = settings()
    assert s.seedvc_dir == tmp_path and s.seedvc_mode == "subprocess"
    with pytest.raises(ValueError):
        settings(seedvc_mode="cloud")
