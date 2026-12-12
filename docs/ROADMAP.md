# LyriX roadmap

One item per day, each delivered as a pull request with tests.
Full design: see the design doc linked in the README.

- [x] Day 1: Project skeleton, config, domain value objects, errors, lyric alignment (`LyricAligner`), auto guide voice from singer pitch
- [x] Day 2: Audio I/O (`AudioClip` load/save via ffmpeg), `FetchStage` (upload + YouTube via yt-dlp, size/length limits)
- [ ] Day 3: `Separator` interface + `DemucsSeparator` (lazy import) + centre-cancel fallback; `AnalyseStage` (phrase detection, WORLD melody, reference clip pick)
- [ ] Day 4: `TtsEngine` interface + `EdgeTts` + `MmsTts`; `WorldRetuner`; `GuideStage` (voice picked by `GuideVoice.from_melody`)
- [ ] Day 5: `VoiceConverter` interface + `SeedVcConverter` (subprocess or in-process, converts only sung phrases) + `ModelRegistry`
- [ ] Day 6: `MixStage` (loudness match, reverb, MP3 + "AI parody" tags), `Stage` base class, `Pipeline`, `JobContext`, `JobQueue` + `GpuWorker`
- [ ] Day 7: SQLite tables (`Song`, `Parody` via SQLModel), repositories, `FileStore` + cleanup, FastAPI routes from the design doc
- [ ] Day 8: React + Vite + TS frontend: upload or YouTube link, preparation progress, phrase view
- [ ] Day 9: Frontend: lyrics editor (with optional timestamps), render progress, preview player, download
- [ ] Day 10: `scripts/smoke.py` GPU end-to-end timing test, speed tuning for the 3-minute target, setup guide for Windows + RTX 3060
- [ ] Day 11: Word-level timing with WhisperX for tighter alignment
- [ ] Day 12: Phrase editor in the UI (drag line boundaries)
- [ ] Day 13: Dockerfile with CUDA, docker-compose
- [ ] Day 14: Rate limiting, "AI parody" label, takedown contact page (pre-launch)
