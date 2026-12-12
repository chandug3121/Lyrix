# LyriX

**New Telugu lyrics, sung in the original singer's voice.**

Give LyriX a Telugu song (upload a file or paste a YouTube link) and your parody lyrics. It separates the singer from the music, builds a guide vocal of your words on the original tune, converts that guide into the original singer's voice, and gives you back a downloadable MP3.

> Status: in development. See [docs/ROADMAP.md](docs/ROADMAP.md).

## How it works

1. **Fetch** the song (upload or yt-dlp).
2. **Separate** vocals and music with Demucs.
3. **Analyse** the singer's phrases and melody (WORLD vocoder) and pick a voice sample.
4. **Align** each parody line to a sung phrase (or to a `[mm:ss]` timestamp you give).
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

## Responsible use

LyriX is for personal parody and fun. Downloading from YouTube may break YouTube's Terms of Service, and songs and singers' voices may be protected. Label outputs as AI parodies and get permission before sharing publicly.
