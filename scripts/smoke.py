#!/usr/bin/env python
"""LyriX GPU smoke test: time one real song clip end to end.

    cd <repo>
    python scripts/smoke.py path/to/song.mp3 [--clip 30] [--speed fast] [--out parody.mp3]

Uses the same settings as the server (LYRIX_* environment variables or
backend/.env when run from backend/). Exit code 0 means a 4-minute song
should finish under 3 minutes, 1 means over budget, 2 means it failed.
See docs/SETUP_WINDOWS.md for the full setup.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from lyrix.smoke import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
