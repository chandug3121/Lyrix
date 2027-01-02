# LyriX roadmap

One item per day, each delivered as a pull request with tests.
Full design: see the design doc linked in the README.

- [x] Day 1: Project skeleton, config, domain value objects, errors, lyric alignment (`LyricAligner`), auto guide voice from singer pitch
- [x] Day 2: Audio I/O (`AudioClip` load/save via ffmpeg), `FetchStage` (upload + YouTube via yt-dlp, size/length limits)
- [x] Day 3: `Separator` interface + `DemucsSeparator` (lazy import) + centre-cancel fallback; `AnalyseStage` (phrase detection, WORLD melody, reference clip pick)
- [x] Day 4: `TtsEngine` interface + `EdgeTts` + `MmsTts`; `WorldRetuner`; `GuideStage` (voice picked by `GuideVoice.from_melody`)
- [x] Day 5: `VoiceConverter` interface + `SeedVcConverter` (subprocess or in-process, converts only sung phrases) + `ModelRegistry`
- [x] Day 6: `MixStage` (loudness match, reverb, MP3 + "AI parody" tags), `Stage` base class, `Pipeline`, `JobContext`, `JobQueue` + `GpuWorker`
- [x] Day 7: SQLite tables (`Song`, `Parody` via SQLModel), repositories, `FileStore` + cleanup, FastAPI routes from the design doc
- [x] Day 8: React + Vite + TS frontend: upload or YouTube link, preparation progress, phrase view
- [x] Day 9: Frontend: lyrics editor (with optional timestamps), render progress, preview player, download
- [x] Day 10: `scripts/smoke.py` GPU end-to-end timing test, speed tuning for the 3-minute target, setup guide for Windows + RTX 3060
- [x] Day 11: Word-level timing with WhisperX for tighter alignment
- [x] Day 12: Phrase editor in the UI (drag line boundaries)
- [x] Day 13: Dockerfile with CUDA, docker-compose
- [x] Day 14: Rate limiting, "AI parody" label, takedown contact page (pre-launch)

## Better lyrics, faster retries (Days 15 to 24)

Days 1 to 14 built the whole path from song to MP3. These items make the lyrics easier to write and a second try cheaper.
The order can change: a real-song run of `scripts/smoke.py` on the RTX 3060 may show speed or sound problems that should come first.

- [x] Day 15: Hear the original singer while editing: `GET /api/songs/{id}/vocals` (MP3 of the separated voice) and a "Music / Singer" switch in the phrase view and phrase editor
- [x] Day 16: Exact line preview: `POST /api/songs/{id}/plan` runs the real `LyricAligner` with word timings, and the editor shows where every line will be sung (replaces the browser's approximate `fitPhrases` preview when the server answers)
- [ ] Day 17: Line-fit hints: count Telugu syllables (aksharas) in each line, compare with the length of its phrase, and warn about lines that would sound rushed or dragged
- [ ] Day 18: Type Telugu with English letters: an offline transliteration switch in the lyrics editor ("nuvvu" becomes "నువ్వు"), and a warning for lines left in English letters
- [ ] Day 19: Quick remix: change only the voice volume of a finished parody by running just `MixStage` on the saved vocals, with no TTS or Seed-VC run
- [ ] Day 20: Re-sing only what changed: reuse the converted vocal of unchanged lines from the previous parody of the same song, so fixing one line doesn't render the whole song again
- [ ] Day 21: Cancel and recover: a Cancel button for waiting and running jobs, a "Try again" that resumes from the failed stage (`resume_from`), and jobs still waiting at a server restart go back in the queue instead of failing
- [ ] Day 22: Versions: list every parody made from a song (`GET /api/songs/{id}/parodies`), play them side by side and reload the lyrics of an earlier one
- [ ] Day 23: Telugu interface: a Telugu / English switch for all page text and error messages, remembered in the browser
- [ ] Day 24: Browser end-to-end tests: Playwright drives the built site against the real API with fake engines (song, lyrics, render, download) on desktop and phone sizes, run in CI
