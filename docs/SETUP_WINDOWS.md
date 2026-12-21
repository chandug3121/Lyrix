# Setting up LyriX on Windows with an RTX 3060

This guide takes a Windows 10 or 11 PC (or laptop) with an NVIDIA RTX 3060 from nothing to a timed end-to-end run, then to the running app. Plan on about an hour, most of it downloads.

Commands are for **PowerShell**. Paths assume the repo lives in `C:\code\lyrix`; use your own.

## 1. What to install first

| What | Why | How |
| --- | --- | --- |
| NVIDIA driver (recent Game Ready or Studio) | CUDA for Demucs and Seed-VC | GeForce Experience / NVIDIA App, or nvidia.com/drivers. Check with `nvidia-smi` |
| Python **3.10** (64-bit) | Seed-VC recommends 3.10 on Windows | `winget install Python.Python.3.10`, tick "Add to PATH" if you use the python.org installer |
| Git | clone LyriX and Seed-VC | `winget install Git.Git` |
| ffmpeg | decoding songs, writing MP3 | `winget install Gyan.FFmpeg`, then open a new terminal and check `ffmpeg -version` |
| Node.js 20 or newer | the web app | `winget install OpenJS.NodeJS.LTS` |

You do **not** need the separate CUDA Toolkit: the PyTorch wheels bring their own CUDA runtime. Only the driver matters.

Turn on long paths once (Seed-VC and Hugging Face caches nest deeply). In an admin PowerShell:

```powershell
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force
git config --global core.longpaths true
```

## 2. One virtual environment for everything

LyriX runs Seed-VC in the same process (`LYRIX_SEEDVC_MODE=inprocess`, the fast way), so LyriX, Demucs and Seed-VC share one venv.

```powershell
cd C:\code
git clone https://github.com/chandug3121/lyrix.git
git clone https://github.com/Plachtaa/seed-vc.git

cd C:\code\lyrix\backend
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
```

### PyTorch with CUDA, then Seed-VC

Seed-VC's `requirements.txt` pins its own PyTorch build with CUDA, so install it first:

```powershell
pip install -r C:\code\seed-vc\requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line must print `True` and your RTX 3060. If it prints `False`, pip picked a CPU-only torch: uninstall it (`pip uninstall -y torch torchvision torchaudio`) and install the CUDA build from the command that [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) gives for Windows + Pip + CUDA, keeping the torch version Seed-VC pins.

### Demucs, WORLD and LyriX

```powershell
pip install demucs pyworld
pip install -r requirements.txt
```

If `pyworld` tries to compile and fails, install "Desktop development with C++" from the Visual Studio Build Tools and run the command again.

### WhisperX (word timing, optional but recommended)

WhisperX times every sung word in the original vocal, so parody lines start on a word and never split one in half. Install it last, after Seed-VC's torch is in place:

```powershell
pip install whisperx
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

If the second line now prints `False` or a different torch version, pip replaced Seed-VC's CUDA torch: reinstall it as in the step above. If you can't make the two agree, set `LYRIX_WORD_TIMING=false`; LyriX then places lines from the loudness of the vocal alone, as before. The first song you prepare downloads the Whisper model and the Telugu aligner (`anuragshas/wav2vec2-large-xlsr-53-telugu`), about 3 GB together for `large-v3`. Optional for offline TTS (`LYRIX_TTS_ENGINE=mms`): `pip install transformers uroman`.

Check the test suite still passes in this venv:

```powershell
python -m pytest -q
```

## 3. Settings

Create `backend\.env` (LyriX reads it when started from `backend\`):

```ini
LYRIX_DEVICE=cuda
LYRIX_SEEDVC_DIR=C:\code\seed-vc
LYRIX_SEEDVC_MODE=inprocess
LYRIX_SPEED=balanced
```

### Speed and quality knobs

`LYRIX_SPEED` picks a profile; any knob you set yourself wins over it.

| Setting | fast | balanced (default) | quality | What it trades |
| --- | --- | --- | --- | --- |
| `LYRIX_SEEDVC_STEPS` | 10 | 25 | 40 | Diffusion steps: the biggest lever on render time. Below 10 the voice gets rough |
| `LYRIX_DEMUCS_SHIFTS` | 0 | 0 | 1 | Each shift is a full extra Demucs pass, for a slightly cleaner vocal |
| `LYRIX_DEMUCS_OVERLAP` | 0.1 | 0.25 | 0.25 | Overlap between Demucs chunks |
| `LYRIX_WHISPER_MODEL` | `small` | `large-v3` | `large-v3` | Whisper model for word timing (song preparation only). `small` is quicker and lighter on memory, but finds fewer words |

Other knobs that matter for speed:

| Setting | Default | Meaning |
| --- | --- | --- |
| `LYRIX_TTS_WORKERS` | `4` | Lyric lines spoken at once for the guide vocal. edge-tts waits on the network, so more workers is faster |
| `LYRIX_DEMUCS_SEGMENT` | model default | Seconds per Demucs chunk. Lower it (e.g. `5`) only if separation runs out of GPU memory |
| `LYRIX_DEMUCS_MODEL` | `htdemucs` | `htdemucs_ft` is a bit cleaner and about 4x slower |
| `LYRIX_SEEDVC_FP16` | `true` | Half precision; keep it on for the 3060 |
| `LYRIX_WORD_TIMING` | `true` | Time the singer's words with WhisperX while preparing a song. `false` skips it |
| `LYRIX_WHISPER_BATCH_SIZE` | `8` | Lower it (e.g. `4`) if word timing runs out of GPU memory |
| `LYRIX_WHISPER_COMPUTE_TYPE` | `float16` on GPU | `int8_float16` saves memory at a small cost in accuracy |

The first run downloads the Demucs and Seed-VC weights (a few GB) into your user cache; later runs start in seconds.

## 4. The smoke test (do this before anything else)

Pick any Telugu song you have as an MP3 and run, still in `backend\` with the venv active:

```powershell
python ..\scripts\smoke.py "C:\Music\song.mp3" --out C:\Music\parody-test.mp3
```

It loads the models (timed separately, because the server does that once at startup), runs the first 30 s of the song through every stage with four sample Telugu lines, and prints something like:

```
LyriX smoke test on a 30.0 s clip
GPU: NVIDIA GeForce RTX 3060 Laptop GPU, peak memory 5.80 GB
Model loading (once at server start): 21.4 s

stage        clip s   4-min s   budget
fetch           0.6       4.8       15
separate        3.1      24.8       30
analyse         1.4      11.2       14
align           0.0       0.0        1
guide           2.4      19.2       25
convert         9.8      78.4       90
mix             0.4       3.2        5
total          17.7     141.6      180

PASS: a 4-minute song should take about 142 s (target 180 s).
```

(Illustrative numbers. Run it and keep your real output.) The "4-min s" column scales each stage to a 4-minute song, which is what the 3-minute target is for. The exit code is 0 for a pass, 1 for over budget, 2 if a stage failed.

Useful flags:

| Flag | Meaning |
| --- | --- |
| `--clip 0` | time the whole song instead of 30 s (the most honest number) |
| `--start 45` | start the clip at 0:45, e.g. to skip a long instrumental intro |
| `--lyrics my_lines.txt` | your own lyrics (UTF-8, one line per phrase) |
| `--speed fast` / `--steps 15` | try a faster setting without editing `.env` |
| `--json report.json` | save the numbers to compare runs |
| `--keep C:\tmp\smoke` | keep every intermediate WAV to listen to |

### If it's over budget

The report marks the slow stages and prints a tip for each. In order of payoff:

1. **convert slow**: lower `LYRIX_SEEDVC_STEPS` (try 15, then `LYRIX_SPEED=fast`). Listen to `--out` each time: pick the lowest steps that still sound like the singer.
2. **analyse slow**: that is mostly WhisperX. Try `LYRIX_WHISPER_MODEL=medium` (or `small`), or `LYRIX_WORD_TIMING=false` to compare.
3. **separate slow**: make sure the "Engines" line says `separator=demucs` (not `centre-cancel`) and that the GPU line is there. Keep `LYRIX_DEMUCS_SHIFTS=0`.
4. **guide slow**: raise `LYRIX_TTS_WORKERS` to 8, or switch to `LYRIX_TTS_ENGINE=mms` on a slow connection.
5. **everything slow**: the laptop is probably on battery or in a power-saving mode. Plug it in, pick the "Best performance" power mode, and make sure the NVIDIA GPU (not the integrated one) is used for `python.exe` in Settings > System > Display > Graphics.

## 5. Run the app

Terminal 1 (API, in `backend\` with the venv active):

```powershell
uvicorn lyrix.main:app --port 8000
```

Terminal 2 (web page):

```powershell
cd C:\code\lyrix\frontend
npm install
npm run dev
```

Open http://localhost:5173. `http://localhost:8000/api/health` should say `"gpu": true` and, after the warm-up, `"models_loaded": true`.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `torch.cuda.is_available()` is `False` | CPU-only torch was installed; reinstall the CUDA build (step 2). Also update the driver |
| `CUDA out of memory` during separation | Close games and browsers using the GPU, set `LYRIX_DEMUCS_SEGMENT=5` |
| `CUDA out of memory` during conversion | Keep `LYRIX_SEEDVC_FP16=true`; as a last resort use `LYRIX_SEEDVC_MODE=subprocess` (slower but frees memory after each song) |
| "The singer's-voice engine isn't set up" | `LYRIX_SEEDVC_DIR` doesn't point at the Seed-VC checkout, or Seed-VC's requirements aren't in this venv |
| Smoke test warns `centre-cancel` | Demucs isn't installed in the venv or failed to load; check the log lines above the report |
| `ffmpeg not found` | Open a new terminal after installing ffmpeg, or add its `bin` folder to PATH |
| Symlink warnings from Hugging Face | Harmless. Turn on Windows Developer Mode to silence them |
| edge-tts errors | It needs internet. Use `LYRIX_TTS_ENGINE=mms` offline |
