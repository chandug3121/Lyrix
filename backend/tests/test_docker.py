"""Keeps the Docker files in step with the settings, without needing Docker."""

import re
from pathlib import Path

import pytest
import yaml

from lyrix.config import Settings

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
COMPOSE_ONLY = {"LYRIX_PORT", "LYRIX_BIND", "LYRIX_YTDLP_VERSION"}


def pins(path: Path) -> dict[str, str]:
    found = re.findall(r"^([\w.-]+)(?:\[\w+\])?==([^\s;#]+)", path.read_text("utf-8"), re.M)
    return {re.sub(r"[-_.]+", "-", name).lower(): version for name, version in found}


@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text("utf-8"))


@pytest.fixture(scope="module")
def dockerfile() -> str:
    return (BACKEND / "Dockerfile").read_text("utf-8")


def test_only_the_api_gets_the_gpu(compose):
    devices = compose["services"]["api"]["deploy"]["resources"]["reservations"]["devices"]
    assert devices == [{"driver": "nvidia", "count": 1, "capabilities": ["gpu"]}]
    assert "deploy" not in compose["services"]["web"]


def test_only_the_web_page_is_published_and_only_locally(compose):
    assert "ports" not in compose["services"]["api"]
    assert compose["services"]["web"]["ports"] == ["${LYRIX_BIND:-127.0.0.1}:${LYRIX_PORT:-8080}:80"]


def test_songs_and_models_survive_a_new_container(compose, dockerfile):
    mounts = dict(v.split(":") for v in compose["services"]["api"]["volumes"])
    assert mounts == {"data": "/data", "models": "/models"}
    assert set(mounts) == set(compose["volumes"])
    assert compose["services"]["api"]["environment"]["LYRIX_DATA_DIR"] == mounts["data"]
    for cache in ("HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME"):
        assert re.search(rf"\b{cache}={mounts['models']}/", dockerfile)


def test_every_lyrix_variable_is_a_real_setting(compose, dockerfile):
    known = {f"LYRIX_{name.upper()}" for name in Settings.model_fields}
    env = compose["services"]["api"]["environment"]
    assert set(env) <= known
    baked = dict(re.findall(r"^\s+(LYRIX_\w+)=(\S+)", dockerfile, re.M))
    # `docker run` without compose behaves the same, except that there is no
    # web container in front of it whose X-Forwarded-For could be believed.
    assert baked == {k: v for k, v in env.items() if k != "LYRIX_TRUSTED_PROXIES"}
    documented = set(re.findall(r"LYRIX_[A-Z_]+", (ROOT / "docs/DOCKER.md").read_text("utf-8")))
    assert documented <= known | COMPOSE_ONLY


def test_one_server_process_without_root(dockerfile):
    runtime = dockerfile.split(" AS runtime", 1)[1]
    assert re.search(r"^USER lyrix$", runtime, re.M)
    cmd = re.findall(r"^CMD (.+)$", runtime, re.M)[-1]
    assert "lyrix.main:app" in cmd and "--workers" not in cmd


def test_yt_dlp_default_version_matches(compose, dockerfile):
    arg = re.search(r"^ARG YTDLP_VERSION=(\S+)$", dockerfile, re.M).group(1)
    assert compose["services"]["api"]["build"]["args"]["YTDLP_VERSION"] == f"${{LYRIX_YTDLP_VERSION:-{arg}}}"
    assert "yt-dlp" not in pins(BACKEND / "requirements-gpu.lock")


def test_lock_follows_the_wanted_pins():
    wanted, locked = pins(BACKEND / "requirements-gpu.in"), pins(BACKEND / "requirements-gpu.lock")
    assert wanted
    assert {name: locked.get(name) for name in wanted} == wanted
    # CTranslate2 before 4.5 needs cuDNN 8; torch 2.4 brings cuDNN 9.
    assert locked["nvidia-cudnn-cu12"].startswith("9.")
    assert tuple(map(int, locked["ctranslate2"].split(".")[:2])) >= (4, 5)
    plain = re.findall(r"^([\w-]+)", (BACKEND / "requirements.txt").read_text("utf-8"), re.M)
    assert {p.lower() for p in plain} - {"yt-dlp"} <= set(locked)


def test_secrets_stay_out_of_the_images():
    backend = (BACKEND / ".dockerignore").read_text("utf-8").split()
    assert "*" in backend and not any(line.startswith("!.env") for line in backend)
    assert ".env*" in (ROOT / "frontend/.dockerignore").read_text("utf-8").split()


def test_api_trusts_exactly_the_web_container(compose):
    assert compose["services"]["api"]["environment"]["LYRIX_TRUSTED_PROXIES"] == "${LYRIX_TRUSTED_PROXIES:-1}"
    conf = (ROOT / "frontend/nginx.conf.template").read_text("utf-8")
    assert "proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;" in conf


def test_nginx_lets_the_largest_allowed_upload_through():
    conf = (ROOT / "frontend/nginx.conf.template").read_text("utf-8")
    limit = int(re.search(r"client_max_body_size (\d+)m;", conf).group(1))
    largest = next(m.le for m in Settings.model_fields["max_upload_mb"].metadata if hasattr(m, "le"))
    assert limit > largest
