# LyriX

Web app: user gives a Telugu song (upload or YouTube link) plus new Telugu lyrics; LyriX returns an MP3 with the new lyrics sung in the original singer's voice (Demucs -> guide vocal via Telugu TTS retuned with WORLD -> Seed-VC zero-shot singing conversion -> mix). Target: under 3 minutes on an RTX 3060.

## Layout
- `backend/` Python 3.10+ package `lyrix` (FastAPI, pipeline stages, engines). Tests in `backend/tests`, run with `cd backend && python -m pytest -q`.
- `frontend/` React + Vite + TypeScript (from Day 8).
- `docs/ROADMAP.md` daily plan. Follow the class names and API from the design (README links it).

## Coding rules
- Heavy ML deps (torch, demucs, seed-vc, pyworld) are imported lazily inside engine classes, never at module top level, so the test suite runs on a plain CPU machine with only `backend/requirements.txt`.
- Every engine sits behind an interface; tests use fakes. Never call the network in tests.
- User-facing failures raise a `LyrixError` subclass with a friendly `user_message`.

## Daily job rules
- One roadmap item per day (date in Asia/Kolkata). If a PR titled `Day N: ...` was already opened today, do nothing.
- Take the first unchecked item in `docs/ROADMAP.md`; tick it in the same PR.
- Branch from `origin/main` (use the branch name the session assigns, else `daily/YYYY-MM-DD-<slug>`). If earlier daily PRs are still open (unmerged), branch from the newest open daily branch instead and say "Stacked on #<n>" in the PR body.
- All tests must pass before pushing. Never push a failing build; never skip or delete tests to get green.
- Commit author: `Anushu <351082406+chandug3121@users.noreply.github.com>`. Commit and PR title: `Day N: <title>` (N = roadmap day number).
- Open a PR to `main`, assign `chandug3121`, request their review. Do not merge.
