"""Remove a parody or a song now, e.g. after a takedown request.

::

    python -m lyrix.takedown "https://your-site/?song=...&parody=..."   # that parody
    python -m lyrix.takedown LINK --song                                # its song and every parody of it

Takes a page link, a download link or a bare id. It deletes the files and
the database rows straight away instead of after ``LYRIX_RETENTION_HOURS``,
and can run while the server is up. Copies people already downloaded can't
be recalled.
"""

from __future__ import annotations

import argparse
import re
import sys
from typing import Sequence

from .config import Settings, get_settings
from .domain.errors import LyrixError
from .storage.files import FileStore
from .storage.repository import Database, ParodyRepository, SongRepository

_IDS = re.compile(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])")


class TakedownError(LyrixError):
    user_message = "Nothing was removed."


def take_down(
    link: str, songs: SongRepository, parodies: ParodyRepository, files: FileStore, whole_song: bool = False
) -> str:
    """Delete what ``link`` points at and return a sentence saying what went.

    A link that names a parody removes only that parody unless ``whole_song``;
    a link that names just a song removes the song and all its parodies.
    """
    ids = _IDS.findall(link)
    if not ids:
        raise TakedownError(user_message="That isn't a LyriX link or id. Nothing was removed.")
    parody = next((p for p in map(parodies.get, ids) if p is not None), None)
    song = songs.get(parody.song_id) if parody else next((s for s in map(songs.get, ids) if s is not None), None)
    if parody is None and song is None:
        raise TakedownError(user_message="No such song or parody here; it may have expired already. Nothing was removed.")

    if parody is not None and not whole_song:
        doomed = [parody]
        song = None
    else:
        doomed = parodies.for_song(song.id)
    if any(not job.status.finished for job in [*doomed, *([song] if song else [])]):
        raise TakedownError(user_message="It's still being made. Try again when it has finished. Nothing was removed.")

    parodies.delete([p.id for p in doomed])
    folders = [files.parody_dir(p.id) for p in doomed]
    if song is not None:
        songs.delete([song.id])
        folders.append(files.song_dir(song.id))
    for folder in folders:
        files.remove(folder)
    left = [str(f) for f in folders if f.exists()]
    if left:
        raise TakedownError(user_message=f"The links no longer work, but delete these folders by hand: {', '.join(left)}")
    if song is not None:
        count = f"{len(doomed)} {'parody' if len(doomed) == 1 else 'parodies'}"
        return f"Removed the song {song.title or song.id} and {count} of it."
    return f"Removed parody {doomed[0].id}."


def main(argv: Sequence[str] | None = None, settings: Settings | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lyrix.takedown", description="Remove a parody or song now.")
    parser.add_argument("link", help="page link, download link or id")
    parser.add_argument("--song", action="store_true", help="also remove the song and every parody of it")
    args = parser.parse_args(argv)
    settings = settings or get_settings()
    db = Database(settings.database_url)
    try:
        db.create_tables()
        print(take_down(args.link, SongRepository(db), ParodyRepository(db), FileStore(settings), args.song))
    except TakedownError as exc:
        print(exc.user_message, file=sys.stderr)
        return 1
    finally:
        db.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
