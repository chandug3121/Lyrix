# Running LyriX with Docker

Two containers: `api` (FastAPI, the GPU worker, CUDA PyTorch, Demucs, Seed-VC, WhisperX, ffmpeg) and `web` (the page, served by nginx, which forwards `/api` to `api`). You don't install Python, CUDA or Seed-VC yourself.

For a setup without Docker, see [SETUP_WINDOWS.md](SETUP_WINDOWS.md).

## 1. What the machine needs

- An NVIDIA GPU with a recent driver (`nvidia-smi` works). The image carries its own CUDA 12.1 runtime.
- About 40 GB of free disk for the build, the image and the model weights.
- Docker Compose 2.24 or newer (`docker compose version`).
- **Windows:** Docker Desktop with the WSL 2 engine. GPU support is included; install only the normal Windows NVIDIA driver, nothing inside WSL.
- **Linux:** Docker Engine plus the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

Check that containers can see the GPU:

```bash
docker run --rm --gpus all ubuntu nvidia-smi
```

## 2. Start it

From the repo folder:

```bash
docker compose up --build -d
docker compose logs -f api      # Ctrl+C stops watching, not the server
```

Open http://localhost:8080. The first build downloads several GB of packages, and the first start downloads the model weights into the `models` volume; later starts reuse both.

`http://localhost:8080/api/health` should say `"gpu": true`, and `"models_loaded": true` once the weights are in (several minutes on the first start). If it stays `false`, `docker compose logs api` says which model failed to load.

## 3. Time one song

Put a song in a folder, for example `songs/`, and run the smoke test. Stop the server first, so the two don't share GPU memory:

```bash
docker compose stop api
docker compose run --rm -v "./songs:/songs:ro" api python -m lyrix.smoke /songs/song.mp3
docker compose start api
```

The report is explained in [SETUP_WINDOWS.md](SETUP_WINDOWS.md#4-the-smoke-test-do-this-before-anything-else).

## 4. Settings

Put any `LYRIX_*` setting in a `.env` file next to `docker-compose.yml`, then run `docker compose up -d` again:

```ini
LYRIX_SPEED=fast
LYRIX_WHISPER_BATCH_SIZE=4
```

Don't copy `backend/.env` there: its paths are for running without Docker. `LYRIX_DATA_DIR` and `LYRIX_SEEDVC_DIR` are fixed inside the container and ignored in this file.

The hourly limits per visitor and the takedown address are described in the [README](../README.md#before-going-public). `LYRIX_TRUSTED_PROXIES` is `1` here, for the web container; make it `2` if a tunnel or another proxy sits in front.

These are only for Docker:

| Setting | Default | Meaning |
| --- | --- | --- |
| `LYRIX_PORT` | `8080` | Port of the web page on this machine |
| `LYRIX_BIND` | `127.0.0.1` | Address it listens on. `0.0.0.0` lets other devices on your network in; LyriX has no login, so don't expose it to the internet like that |
| `LYRIX_YTDLP_VERSION` | see `docker-compose.yml` | yt-dlp version to build in |

## 5. Everyday commands

| To | Run |
| --- | --- |
| Update after `git pull` | `docker compose up --build -d` |
| Fix YouTube links that stopped working | set `LYRIX_YTDLP_VERSION` to the [newest yt-dlp](https://pypi.org/project/yt-dlp/), then `docker compose up --build -d` |
| Remove a parody after a takedown request | `docker compose exec api python -m lyrix.takedown "LINK"` (`--song` for the whole song) |
| Stop, keeping songs and models | `docker compose down` |
| Delete songs and downloaded models too | `docker compose down -v` |

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `could not select device driver "nvidia"` | The NVIDIA Container Toolkit is missing or Docker wasn't restarted after installing it. On Windows, switch Docker Desktop to the WSL 2 engine |
| `"gpu": false` in `/api/health` | Update the NVIDIA driver, then `docker compose up -d --force-recreate api` |
| The page says it couldn't reach LyriX | The API is still starting or has stopped: `docker compose logs api` |
| `CUDA out of memory` | Close other GPU programs; set `LYRIX_DEMUCS_SEGMENT=5` or `LYRIX_WHISPER_BATCH_SIZE=4` |
| "port is already allocated" | Set `LYRIX_PORT` to a free port |
| Build stops at the import check | An engine's package is missing or broken; the lines above it name which |

## Changing the packages

Edit `backend/requirements-gpu.in` and rebuild `requirements-gpu.lock` with the command at its top. `requirements.txt` stays the small CPU-only list the tests use.
