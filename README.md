# LyriX

**New Telugu lyrics, sung in the original singer's voice.**

Give LyriX a Telugu song (upload a file or paste a YouTube link) and your parody lyrics. It separates the singer from the music, builds a guide vocal of your words on the original tune, converts that guide into the original singer's voice, and gives you back a downloadable MP3.

> Status: in development. See [docs/ROADMAP.md](docs/ROADMAP.md).

## How it works

1. **Fetch** the song (upload or yt-dlp).
2. **Separate** vocals and music with Demucs.
3. **Analyse** the singer's phrases and melody (WORLD vocoder), time every sung word (WhisperX, optional) and pick a voice sample.
4. **Align** each parody line to a sung phrase (or to a `[mm:ss]` timestamp you give). With word timings, phrases are trimmed to their words, split at breaths, and a timestamp snaps to the nearest word onset.
5. **Guide**: Telugu TTS says each line; it is stretched and retuned to the singer's melody. The TTS voice (male or female) is picked automatically from the singer's pitch.
6. **Convert** the guide into the singer's voice with Seed-VC (zero-shot, no training).
7. **Mix** over the instrumental and export MP3.

## Tech stack

FastAPI, SQLite (SQLModel), a single GPU worker, Demucs, pyworld, edge-tts / MMS-TTS, Seed-VC, React + Vite + TypeScript.

Design doc (tech stack, HLD, LLD, API): https://claude.ai/artifact/TLXnS8UUGi4gP36mmaSsXv

## Development

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
```

### Setting up the GPU machine

Step-by-step for Windows with an RTX 3060 (drivers, CUDA PyTorch, Demucs, Seed-VC, settings, troubleshooting): [docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md).

### Running with Docker

With an NVIDIA GPU, Docker and (on Linux) the NVIDIA Container Toolkit, this builds and starts everything at http://localhost:8080:

```bash
docker compose up --build -d
```

Requirements, settings and troubleshooting: [docs/DOCKER.md](docs/DOCKER.md).

### GPU smoke test

Before anything else on a new machine, time one real song end to end:

```bash
cd backend
python ../scripts/smoke.py path/to/song.mp3 --out parody-test.mp3   # first 30 s; --clip 0 for the whole song
```

It loads the models, runs every stage, and prints the time per stage, scaled to a 4-minute song, against the 3-minute target. Slow stages are flagged with a tip on what to change. Exit code 0 means on target, 1 over budget, 2 a stage failed.

### Speed vs quality

`LYRIX_SPEED` (`fast`, `balanced` (default) or `quality`) sets Seed-VC steps (10, 25, 40) and Demucs shifts and overlap; any setting you give yourself wins over the profile. `LYRIX_TTS_WORKERS` (default 4) speaks that many lyric lines at once for the guide vocal. Demucs can be tuned with `LYRIX_DEMUCS_MODEL`, `LYRIX_DEMUCS_SHIFTS`, `LYRIX_DEMUCS_OVERLAP` and `LYRIX_DEMUCS_SEGMENT`. Details in the setup guide.

### Seed-VC (singer's voice)

LyriX runs Seed-VC from a local checkout of https://github.com/Plachtaa/seed-vc (install its own requirements, which bring torch). Point LyriX at it with environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `LYRIX_SEEDVC_DIR` | (none) | Path to the Seed-VC checkout |
| `LYRIX_SEEDVC_MODE` | `inprocess` | `inprocess` keeps the model on the GPU between songs; `subprocess` runs `inference.py` each time (slower, isolates crashes) |
| `LYRIX_SEEDVC_PYTHON` | current Python | Interpreter for `subprocess` mode, e.g. Seed-VC's own venv |
| `LYRIX_SEEDVC_STEPS` | from `LYRIX_SPEED` (`25`) | Diffusion steps: fewer is faster, more is cleaner |
| `LYRIX_SEEDVC_CFG_RATE` | `0.7` | Seed-VC inference CFG rate |
| `LYRIX_SEEDVC_FP16` | `true` | Half precision on the GPU |
| `LYRIX_SEEDVC_TIMEOUT` | `600` | Seconds before a subprocess conversion is stopped |

Only the sung lines are converted (padded and joined into stretches of at most 30 s), so silence between lines costs nothing.

### Running the API server

```bash
cd backend
uvicorn lyrix.main:app --port 8000
```

On startup it creates the SQLite database (`data/lyrix.db`), starts the GPU worker and the hourly cleanup, and loads Demucs and Seed-VC in the background. Interactive API docs are at http://localhost:8000/docs.

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| POST | `/api/songs` | multipart: `file` or `youtube_url` | 202 `{song_id, status, queue_position}` |
| GET | `/api/songs/{song_id}` | | `{status, stage, progress, title, duration, phrase_count, phrases, phrases_edited, queue_position, error}` |
| PUT | `/api/songs/{song_id}/phrases` | JSON `{phrases: [{start, end}]}`: same number of phrases, in order, no overlaps, each at least 0.5 s | `{phrases, phrases_edited}` |
| DELETE | `/api/songs/{song_id}/phrases` | | the detected phrases again: `{phrases, phrases_edited: false}` |
| GET | `/api/songs/{song_id}/instrumental` | | MP3 of the music without vocals |
| GET | `/api/songs/{song_id}/vocals` | | MP3 of the original singer without the music |
| POST | `/api/songs/{song_id}/plan` | JSON `{lyrics}` | where each line would be sung, in typed order: `{lines: [{text, start, end, stamped}]}`; 400 with the reason if the lines can't be placed |
| POST | `/api/songs/{song_id}/parodies` | JSON `{lyrics, pitch_shift, vocal_gain_db}` (both -12 to 12) | 202 `{parody_id, status, queue_position}` |
| GET | `/api/parodies/{parody_id}` | | `{status, stage, progress, queue_position, eta_seconds, timings, error, download_url}` |
| GET | `/api/parodies/{parody_id}/download` | | `parody.mp3` as an attachment |
| GET | `/api/site` | | `{contact_email, retention_hours}` for the takedown page |
| GET | `/api/health` | | `{gpu, models_loaded, queue_length}` |

`queue_position` counts the jobs ahead (0 means next or running). Errors come back as `{"detail": "<a sentence for the user>"}`; a visitor over the hourly limit gets 429 with a `Retry-After` header. Song and parody files and records are deleted `LYRIX_RETENTION_HOURS` (default 24) after they were made.

### Running the web app

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173, forwards /api to http://localhost:8000
npm test           # Vitest + Testing Library, no server needed
npm run build      # static files in frontend/dist
```

Start the API server first (see above). Set `LYRIX_API_URL` if it runs somewhere other than `http://localhost:8000`. The page lets you upload a song or paste a YouTube link, shows the preparation steps and queue position (polling every 2 s), then lists the sung phrases on a timeline; click a phrase to play it. The "Music / Singer" switch, by the player and in the phrase editor, changes between the music alone and the original singer alone without losing your place.

If a phrase starts or ends in the wrong place, click it and drag its edges in the zoomed-in strip (or focus an edge and use the arrow keys: 0.05 s a step, 0.5 s with Shift). Changes save by themselves, the lyric line placed on that phrase follows them, and "Reset all phrases" brings back what LyriX detected.

Below the phrases is the lyrics editor: one Telugu line per phrase, or start a line with `[mm:ss]` to place it yourself ("Stamp line" inserts the music player's current time on the line under the cursor). "Where each line goes" shows the exact start and end of every line, worked out by the same `LyricAligner` the render uses (word timings included), and you are told before rendering if timestamps leave no room for a line. While the server hasn't answered, the page shows its own approximate times. The editor checks the lyrics before sending and has optional pitch shift and voice volume sliders. Drafts are kept in the browser per song. After "Make my parody" the page shows the render steps with a time estimate, then a preview player and a Download MP3 button. The song and parody ids are kept in the address bar (`?song=...&parody=...`), so a reload picks up where you were and Back returns to the lyrics.

### Deploying the web app on Netlify

`netlify.toml` builds `frontend/` and publishes `frontend/dist`. Netlify only hosts the static page; the API server needs a GPU and must run somewhere reachable over HTTPS (for example a GPU cloud VM, or your own PC exposed through a tunnel).

1. On Netlify, set the environment variable `VITE_API_URL` to the API server's address, e.g. `https://api.example.com` (no trailing `/api`), and redeploy. Without it the page calls `/api` on its own site and shows "We couldn't reach LyriX".
2. On the API server, allow the Netlify site to call it: `LYRIX_CORS_ORIGINS='["https://your-site.netlify.app"]'`.

### Before going public

| Variable | Default | Meaning |
| --- | --- | --- |
| `LYRIX_CONTACT_EMAIL` | (none) | Address on the takedown page (`?page=takedown`, linked from every page's footer). Anyone can see it, so use one made for this |
| `LYRIX_SONGS_PER_HOUR` | `10` | Songs one visitor (IP address) may add per hour; `0` turns the limit off |
| `LYRIX_PARODIES_PER_HOUR` | `20` | Parodies one visitor may make per hour; `0` turns the limit off |
| `LYRIX_TRUSTED_PROXIES` | `0` (`1` with Docker Compose) | How many reverse proxies in front of the API add to `X-Forwarded-For`. Too low and all visitors share one limit; too high and a visitor can dodge it |

Set `LYRIX_TRUSTED_PROXIES` to match how visitors reach the API: `1` for one proxy or tunnel straight to it, and one more for each proxy in front of that (a tunnel to the Docker Compose web page makes `2`).

Every parody is labelled as an AI parody: on the result page, in the download's file name, and in the MP3's title, genre and comment tags.

To act on a takedown request, on the server (with Docker, put `docker compose exec api` in front):

```bash
python -m lyrix.takedown "https://your-site/?song=...&parody=..."   # that parody
python -m lyrix.takedown LINK --song                                # its song and every parody of it
```

## Responsible use

LyriX is for personal parody and fun. Downloading from YouTube may break YouTube's Terms of Service, and songs and singers' voices may be protected. Label outputs as AI parodies and get permission before sharing publicly.
