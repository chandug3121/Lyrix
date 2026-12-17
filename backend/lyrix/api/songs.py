"""``/api/songs``: start song preparation, poll it, get the instrumental,
and start a parody of a prepared song."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse

from ..domain.errors import LyrixError
from ..domain.models import JobStatus, Song, SourceKind
from ..engines.youtube import is_youtube_url
from ..jobs.pipeline import JobKind
from ..stages.analyse import PHRASES_FILE
from ..stages.fetch import ALLOWED_EXTENSIONS, UploadSource, YouTubeSource
from .deps import Services, services
from .parodies import download_name, queue_parody
from .schemas import ParodyCreated, ParodyRequest, PhraseOut, SongCreated, SongOut

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/songs", tags=["songs"])

SONG_NOT_FOUND = "We couldn't find that song. It may have expired; please add it again."
CHUNK = 1 << 20


def get_song(song_id: str, svc: Services) -> Song:
    song = svc.songs.get(song_id) if len(song_id) <= 32 else None
    if song is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, SONG_NOT_FOUND)
    return song


async def _read_upload(file: UploadFile, limit: int, limit_mb: int) -> bytes:
    data = bytearray()
    while chunk := await file.read(CHUNK):
        data += chunk
        if len(data) > limit:
            raise HTTPException(
                413, f"That file is too big. The limit is {limit_mb} MB."
            )
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "That file is empty.")
    return bytes(data)


@router.post("", status_code=status.HTTP_202_ACCEPTED, response_model=SongCreated)
async def create_song(
    svc: Annotated[Services, Depends(services)],
    file: Annotated[UploadFile | None, File()] = None,
    youtube_url: Annotated[str | None, Form()] = None,
) -> SongCreated:
    youtube_url = (youtube_url or "").strip() or None
    if (file is None) == (youtube_url is None):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Please upload a song or paste a YouTube link (just one).")

    if file is not None:
        filename = Path(file.filename or "song").name
        if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Please upload an audio file such as MP3, WAV or M4A."
            )
        data = await _read_upload(file, svc.settings.max_upload_bytes, svc.settings.max_upload_mb)
        source: UploadSource | YouTubeSource = UploadSource(filename, data)
        song = svc.songs.create(SourceKind.UPLOAD, filename)
    else:
        assert youtube_url is not None
        if not is_youtube_url(youtube_url):
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "That doesn't look like a YouTube video link.")
        source = YouTubeSource(youtube_url)
        song = svc.songs.create(SourceKind.YOUTUBE, youtube_url)

    try:
        position = svc.queue.submit(JobKind.SONG, song.id, {"source": source})
    except LyrixError as exc:
        log.warning("could not queue song %s: %s", song.id, exc)
        svc.songs.mark_failed(song.id, None, exc.user_message)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, exc.user_message) from exc
    ahead = svc.jobs_ahead(song.id)
    return SongCreated(song_id=song.id, status=JobStatus.QUEUED, queue_position=ahead if ahead is not None else position - 1)


def _phrases(svc: Services, song: Song) -> list[PhraseOut]:
    if song.status is not JobStatus.DONE:
        return []
    try:
        meta = json.loads((svc.files.song_dir(song.id) / PHRASES_FILE).read_text(encoding="utf-8"))
        return [PhraseOut(index=i, start=p["start"], end=p["end"]) for i, p in enumerate(meta["phrases"])]
    except (OSError, ValueError, KeyError, TypeError):
        log.warning("phrases unreadable for song %s", song.id)
        return []


@router.get("/{song_id}", response_model=SongOut)
def read_song(song_id: str, svc: Annotated[Services, Depends(services)]) -> SongOut:
    song = get_song(song_id, svc)
    return SongOut(
        song_id=song.id,
        status=song.status,
        stage=song.stage,
        progress=song.progress,
        title=song.title,
        duration=song.duration_s,
        phrase_count=song.phrase_count,
        phrases=_phrases(svc, song),
        queue_position=svc.jobs_ahead(song.id) if song.status is JobStatus.QUEUED else None,
        error=song.error,
    )


def require_prepared(song: Song) -> None:
    if song.status is JobStatus.FAILED:
        raise HTTPException(status.HTTP_409_CONFLICT, "This song couldn't be prepared. Please add it again.")
    if song.status is not JobStatus.DONE:
        raise HTTPException(status.HTTP_409_CONFLICT, "This song is still being prepared. Please wait a moment.")


@router.get("/{song_id}/instrumental", response_class=FileResponse)
def instrumental(song_id: str, svc: Annotated[Services, Depends(services)]) -> FileResponse:
    song = get_song(song_id, svc)
    require_prepared(song)
    mp3, wav = svc.files.instrumental_mp3(song.id), svc.files.instrumental_wav(song.id)
    if not mp3.is_file():
        if not wav.is_file():
            raise HTTPException(status.HTTP_410_GONE, "This song's files have expired. Please add it again.")
        try:
            svc.encode_mp3(wav, mp3)
        except LyrixError as exc:
            log.warning("instrumental encode failed for %s: %s", song.id, exc)
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, exc.user_message) from exc
    return FileResponse(mp3, media_type="audio/mpeg", filename=download_name(song.title, "instrumental"))


@router.post("/{song_id}/parodies", status_code=status.HTTP_202_ACCEPTED, response_model=ParodyCreated)
def create_parody(
    song_id: str, body: ParodyRequest, svc: Annotated[Services, Depends(services)]
) -> ParodyCreated:
    song = get_song(song_id, svc)
    require_prepared(song)
    if not svc.files.song_dir(song.id).is_dir():
        raise HTTPException(status.HTTP_410_GONE, "This song's files have expired. Please add it again.")
    return queue_parody(svc, song, body)
