"""``/api/parodies``: poll a parody render and download the MP3."""

from __future__ import annotations

import logging
import re
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse

from ..domain.errors import LyrixError
from ..domain.models import PARODY_STAGES, JobStatus, Parody, Song, utcnow
from ..jobs.pipeline import JobKind
from .deps import Services, services
from .schemas import ParodyCreated, ParodyOut, ParodyRequest

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/parodies", tags=["parodies"])

PARODY_NOT_FOUND = "We couldn't find that parody. It may have expired."


def queue_parody(svc: Services, song: Song, body: ParodyRequest, visitor: str) -> ParodyCreated:
    svc.parody_limit.hit(visitor)
    parody = svc.parodies.create(song.id, body.lyrics, body.pitch_shift, body.vocal_gain_db)
    params = {
        "song_id": song.id,
        "lyrics": body.lyrics,
        "pitch_shift": body.pitch_shift,
        "vocal_gain_db": body.vocal_gain_db,
        "title": song.title or "LyriX parody",
    }
    try:
        position = svc.queue.submit(JobKind.PARODY, parody.id, params)
    except LyrixError as exc:
        svc.parody_limit.undo(visitor)
        log.warning("could not queue parody %s: %s", parody.id, exc)
        svc.parodies.mark_failed(parody.id, None, exc.user_message)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, exc.user_message) from exc
    ahead = svc.jobs_ahead(parody.id)
    return ParodyCreated(
        parody_id=parody.id, status=JobStatus.QUEUED, queue_position=ahead if ahead is not None else position - 1
    )


def get_parody(parody_id: str, svc: Services) -> Parody:
    parody = svc.parodies.get(parody_id) if len(parody_id) <= 32 else None
    if parody is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, PARODY_NOT_FOUND)
    return parody


def eta_seconds(svc: Services, parody: Parody, ahead: int | None) -> int | None:
    """Rough seconds until done: what's left of this job, plus the jobs ahead,
    each guessed from recent parody render times."""
    if parody.status.finished:
        return None
    typical = svc.typical_parody_seconds()
    if parody.status is JobStatus.RUNNING:
        left = typical * (100.0 - parody.progress) / 100.0
        if parody.started_at is not None and parody.progress >= 10:
            elapsed = (utcnow() - parody.started_at).total_seconds()
            left = elapsed * (100.0 - parody.progress) / parody.progress
        return max(1, int(round(left)))
    return int(round(typical * (1 + (ahead or 0))))


@router.get("/{parody_id}", response_model=ParodyOut)
def read_parody(parody_id: str, svc: Annotated[Services, Depends(services)]) -> ParodyOut:
    parody = get_parody(parody_id, svc)
    ahead = svc.jobs_ahead(parody.id) if parody.status is JobStatus.QUEUED else None
    done = parody.status is JobStatus.DONE
    stage_order = {s.value: i for i, s in enumerate(PARODY_STAGES)}
    timings = dict(sorted((parody.timings or {}).items(), key=lambda kv: stage_order.get(kv[0], 99)))
    return ParodyOut(
        parody_id=parody.id,
        song_id=parody.song_id,
        status=parody.status,
        stage=parody.stage,
        progress=parody.progress,
        queue_position=ahead,
        eta_seconds=eta_seconds(svc, parody, ahead),
        timings=timings,
        error=parody.error,
        download_url=f"/api/parodies/{parody.id}/download" if done else None,
    )


def download_name(title: str | None, suffix: str = "AI parody") -> str:
    clean = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " ", title or "").strip() or "LyriX"
    return f"{clean[:100]} ({suffix}).mp3"


@router.get("/{parody_id}/download", response_class=FileResponse)
def download(parody_id: str, svc: Annotated[Services, Depends(services)]) -> FileResponse:
    parody = get_parody(parody_id, svc)
    if parody.status is JobStatus.FAILED:
        raise HTTPException(status.HTTP_409_CONFLICT, "This parody didn't finish, so there's nothing to download.")
    if parody.status is not JobStatus.DONE:
        raise HTTPException(status.HTTP_409_CONFLICT, "Your parody isn't ready yet. Please wait a moment.")
    path = svc.files.parody_mp3(parody.id)
    if not path.is_file():
        raise HTTPException(status.HTTP_410_GONE, "This parody has expired. Please make it again.")
    song = svc.songs.get(parody.song_id)
    return FileResponse(path, media_type="audio/mpeg", filename=download_name(song.title if song else None))
