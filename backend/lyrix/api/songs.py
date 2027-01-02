"""``/api/songs``: start song preparation, poll it, get its music
or its singer, move its phrase boundaries, preview where lyric lines go, and start a parody of a prepared song."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse

from ..audio import wav_duration
from ..domain.errors import LyrixError
from ..domain.models import JobStatus, Song, SourceKind
from ..domain.values import Phrase
from ..engines.youtube import is_youtube_url
from ..jobs.pipeline import JobKind
from ..stages.align import plan_song
from ..stages.fetch import ALLOWED_EXTENSIONS, UploadSource, YouTubeSource
from ..stages.phrases import SongPhrases, load_phrases, reset_phrases, save_phrases
from ..stages.wordtiming import load_words
from .deps import Services, services
from .limits import visitor_key
from .parodies import download_name, queue_parody
from .schemas import (
    ParodyCreated,
    ParodyRequest,
    PhraseOut,
    PhrasesOut,
    PhrasesRequest,
    PlannedLineOut,
    PlanOut,
    PlanRequest,
    SongCreated,
    SongOut,
)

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
    request: Request,
    svc: Annotated[Services, Depends(services)],
    file: Annotated[UploadFile | None, File()] = None,
    youtube_url: Annotated[str | None, Form()] = None,
) -> SongCreated:
    visitor = visitor_key(request, svc.settings.trusted_proxies)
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
        svc.song_limit.hit(visitor)
        source: UploadSource | YouTubeSource = UploadSource(filename, data)
        song = svc.songs.create(SourceKind.UPLOAD, filename)
    else:
        assert youtube_url is not None
        if not is_youtube_url(youtube_url):
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "That doesn't look like a YouTube video link.")
        svc.song_limit.hit(visitor)
        source = YouTubeSource(youtube_url)
        song = svc.songs.create(SourceKind.YOUTUBE, youtube_url)

    try:
        position = svc.queue.submit(JobKind.SONG, song.id, {"source": source})
    except LyrixError as exc:
        svc.song_limit.undo(visitor)
        log.warning("could not queue song %s: %s", song.id, exc)
        svc.songs.mark_failed(song.id, None, exc.user_message)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, exc.user_message) from exc
    ahead = svc.jobs_ahead(song.id)
    return SongCreated(song_id=song.id, status=JobStatus.QUEUED, queue_position=ahead if ahead is not None else position - 1)


def _phrases_out(result: SongPhrases) -> PhrasesOut:
    rows = [PhraseOut(index=i, start=p.start, end=p.end) for i, p in enumerate(result.phrases)]
    return PhrasesOut(phrases=rows, phrases_edited=result.edited)


def _phrases(svc: Services, song: Song) -> PhrasesOut:
    if song.status is JobStatus.DONE:
        try:
            return _phrases_out(load_phrases(svc.files.song_dir(song.id)))
        except LyrixError as exc:
            log.warning("phrases unreadable for song %s: %s", song.id, exc)
    return PhrasesOut(phrases=[], phrases_edited=False)


@router.get("/{song_id}", response_model=SongOut)
def read_song(song_id: str, svc: Annotated[Services, Depends(services)]) -> SongOut:
    song = get_song(song_id, svc)
    current = _phrases(svc, song)
    return SongOut(
        song_id=song.id,
        status=song.status,
        stage=song.stage,
        progress=song.progress,
        title=song.title,
        duration=song.duration_s,
        phrase_count=song.phrase_count,
        phrases=current.phrases,
        phrases_edited=current.phrases_edited,
        queue_position=svc.jobs_ahead(song.id) if song.status is JobStatus.QUEUED else None,
        error=song.error,
    )


def require_prepared(song: Song) -> None:
    if song.status is JobStatus.FAILED:
        raise HTTPException(status.HTTP_409_CONFLICT, "This song couldn't be prepared. Please add it again.")
    if song.status is not JobStatus.DONE:
        raise HTTPException(status.HTTP_409_CONFLICT, "This song is still being prepared. Please wait a moment.")


def _prepared_dir(song: Song, svc: Services) -> Path:
    require_prepared(song)
    folder = svc.files.song_dir(song.id)
    if not folder.is_dir():
        raise HTTPException(status.HTTP_410_GONE, "This song's files have expired. Please add it again.")
    return folder


@router.put("/{song_id}/phrases", response_model=PhrasesOut)
def edit_phrases(song_id: str, body: PhrasesRequest, svc: Annotated[Services, Depends(services)]) -> PhrasesOut:
    """Move the phrase boundaries; the next parody of this song uses them."""
    song = get_song(song_id, svc)
    folder = _prepared_dir(song, svc)
    return _phrases_out(save_phrases(folder, [Phrase(p.start, p.end) for p in body.phrases], song.duration_s))


@router.delete("/{song_id}/phrases", response_model=PhrasesOut)
def restore_phrases(song_id: str, svc: Annotated[Services, Depends(services)]) -> PhrasesOut:
    """Undo every edit: back to the phrases LyriX detected."""
    return _phrases_out(reset_phrases(_prepared_dir(get_song(song_id, svc), svc)))


def _stem_mp3(svc: Services, song: Song, wav: Path, mp3: Path, suffix: str) -> FileResponse:
    """One separated stem as an MP3, encoded the first time it's asked for.

    Players often drop a slow request and ask again, so the lock makes the
    second request wait for the first one's file instead of encoding over it.
    """
    with svc.encode_lock:
        if not mp3.is_file():
            if not wav.is_file():
                raise HTTPException(status.HTTP_410_GONE, "This song's files have expired. Please add it again.")
            try:
                svc.encode_mp3(wav, mp3)
            except LyrixError as exc:
                log.warning("%s encode failed for %s: %s", suffix, song.id, exc)
                raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, exc.user_message) from exc
    return FileResponse(mp3, media_type="audio/mpeg", filename=download_name(song.title, suffix))


@router.get("/{song_id}/instrumental", response_class=FileResponse)
def instrumental(song_id: str, svc: Annotated[Services, Depends(services)]) -> FileResponse:
    """The music without the singer."""
    song = get_song(song_id, svc)
    require_prepared(song)
    return _stem_mp3(svc, song, svc.files.instrumental_wav(song.id), svc.files.instrumental_mp3(song.id), "instrumental")


@router.get("/{song_id}/vocals", response_class=FileResponse)
def vocals(song_id: str, svc: Annotated[Services, Depends(services)]) -> FileResponse:
    """The original singer without the music, to listen to while editing."""
    song = get_song(song_id, svc)
    require_prepared(song)
    return _stem_mp3(svc, song, svc.files.vocals_wav(song.id), svc.files.vocals_mp3(song.id), "vocals")


@router.post("/{song_id}/plan", response_model=PlanOut)
def plan_lines(song_id: str, body: PlanRequest, svc: Annotated[Services, Depends(services)]) -> PlanOut:
    """Where each line would be sung if a parody were made now. Nothing is
    queued or stored, so it doesn't count towards the hourly limit."""
    song = get_song(song_id, svc)
    folder = _prepared_dir(song, svc)
    wav = svc.files.instrumental_wav(song.id)  # the render takes the song's length from this file too
    if not wav.is_file():
        raise HTTPException(status.HTTP_410_GONE, "This song's files have expired. Please add it again.")
    plan = plan_song(folder, body.lyrics, wav_duration(wav), load_words(folder))
    return PlanOut(
        lines=[
            PlannedLineOut(text=p.line.text, start=p.line.start, end=p.line.end, stamped=p.stamped)
            for p in sorted(plan, key=lambda p: p.index)
        ]
    )


@router.post("/{song_id}/parodies", status_code=status.HTTP_202_ACCEPTED, response_model=ParodyCreated)
def create_parody(
    song_id: str, body: ParodyRequest, request: Request, svc: Annotated[Services, Depends(services)]
) -> ParodyCreated:
    song = get_song(song_id, svc)
    _prepared_dir(song, svc)
    return queue_parody(svc, song, body, visitor_key(request, svc.settings.trusted_proxies))
