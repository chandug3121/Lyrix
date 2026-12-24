"""FastAPI app factory: the composition root.

``build_services(settings)`` makes everything once: database and
repositories, ``FileStore``, ``ModelRegistry``, the song and parody
``Pipeline`` objects with their stages and engines, the ``JobQueue`` and
the ``GpuWorker`` (which records job state through ``RepositoryListener``).
``create_app`` wires the routes to it. On startup the app creates the
tables, fails jobs a previous process left unfinished, starts the worker
and the hourly cleanup, and loads the models in the background.

Run it with ``uvicorn lyrix.main:app``.
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .api import parodies, songs
from .api.deps import Services
from .api.schemas import HealthOut, SiteOut
from .config import Settings, get_settings
from .domain.errors import LyrixError, RateLimitError
from .engines.pitch import WorldPitchTracker
from .engines.registry import ModelRegistry
from .engines.retune import WorldRetuner
from .engines.tts import default_tts
from .engines.youtube import YtDlpDownloader
from .jobs.pipeline import JobKind, Pipeline
from .jobs.queue import GpuWorker, JobQueue, folder_context_factory
from .stages.align import AlignStage
from .stages.analyse import AnalyseStage
from .stages.convert import ConvertStage
from .stages.fetch import FetchStage
from .stages.guide import GuideStage
from .stages.mix import MixStage
from .stages.separate import SeparateStage
from .storage.files import Cleaner, FileStore
from .storage.repository import Database, ParodyRepository, RepositoryListener, SongRepository

log = logging.getLogger(__name__)

GENERIC_ERROR = LyrixError.user_message


def build_pipelines(settings: Settings, registry: ModelRegistry) -> dict[JobKind, Pipeline]:
    song = Pipeline(
        "song",
        [
            FetchStage(settings, downloader=YtDlpDownloader()),
            SeparateStage(registry.separator),
            AnalyseStage(WorldPitchTracker(), word_timer=registry.word_timer),
        ],
    )
    parody = Pipeline(
        "parody",
        [
            AlignStage(),
            GuideStage(
                default_tts(settings.tts_engine, settings.device), WorldRetuner(), workers=settings.tts_workers
            ),
            ConvertStage(registry.converter),
            MixStage(),
        ],
    )
    return {JobKind.SONG: song, JobKind.PARODY: parody}


def _free_gpu_memory() -> None:
    import sys

    torch = sys.modules.get("torch")  # only if an engine already imported it
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_services(
    settings: Settings | None = None,
    registry: ModelRegistry | None = None,
    pipelines: dict[JobKind, Pipeline] | None = None,
) -> Services:
    settings = settings or get_settings()
    db = Database(settings.database_url)
    song_repo, parody_repo = SongRepository(db), ParodyRepository(db)
    files = FileStore(settings)
    if pipelines is None:
        registry = registry or ModelRegistry(settings)
        pipelines = build_pipelines(settings, registry)
    queue = JobQueue()
    worker = GpuWorker(
        queue,
        pipelines,
        folder_context_factory(settings),
        RepositoryListener(song_repo, parody_repo),
        after_job=_free_gpu_memory,
    )
    cleaner = Cleaner(files, song_repo, parody_repo, timedelta(hours=settings.retention_hours))
    return Services(settings, db, song_repo, parody_repo, files, queue, worker, cleaner, registry=registry)


def _warm_up(svc: Services) -> None:
    if svc.registry is None:
        return
    try:
        svc.warm_up = svc.registry.warm_up()
        log.info("models loaded: %s; failed: %s", svc.warm_up.loaded, svc.warm_up.failed)
    except Exception:
        log.exception("model warm-up crashed")


def create_app(svc: Services | None = None, background: bool = True) -> FastAPI:
    """``background=False`` (tests) skips the worker thread, cleanup thread and
    model loading; tests drive jobs with ``svc.worker.run_once()``."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        services: Services = app.state.services
        services.db.create_tables()
        stale = services.songs.fail_unfinished() + services.parodies.fail_unfinished()
        if stale:
            log.warning("marked %d unfinished jobs from a previous run as failed", stale)
        if background:
            services.worker.start()
            services.cleaner.start()
            threading.Thread(target=_warm_up, args=(services,), name="lyrix-warm-up", daemon=True).start()
        try:
            yield
        finally:
            services.queue.close()
            if background:
                services.worker.stop()
                services.cleaner.stop()
            services.db.dispose()

    app = FastAPI(title="LyriX", version="0.7.0", lifespan=lifespan)
    app.state.services = svc if svc is not None else build_services()
    origins = [o.rstrip("/") for o in app.state.services.settings.cors_origins]
    if origins and not app.state.services.settings.contact_email:
        log.warning("LYRIX_CONTACT_EMAIL is not set, so the takedown page has no address to write to")
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["*"],
            expose_headers=["Content-Disposition"],
        )
    app.include_router(songs.router)
    app.include_router(parodies.router)

    @app.get("/api/health", response_model=HealthOut, tags=["health"])
    def health(request: Request) -> HealthOut:
        services: Services = request.app.state.services
        report = services.warm_up
        return HealthOut(
            gpu=services.gpu_check(), models_loaded=bool(report and report.ok), queue_length=len(services.queue)
        )

    @app.get("/api/site", response_model=SiteOut, tags=["site"])
    def site(request: Request) -> SiteOut:
        """What the takedown page shows."""
        settings = request.app.state.services.settings
        return SiteOut(contact_email=settings.contact_email, retention_hours=settings.retention_hours)

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        msg = "Please check what you sent and try again."
        if errors:
            first = errors[0]
            text = str(first.get("msg", ""))
            if first.get("type") == "value_error":
                msg = text.removeprefix("Value error, ")
            elif first.get("type") == "missing":
                field = str(first.get("loc", ["", "value"])[-1]).replace("_", " ")
                msg = f"Please include {field}."
        return JSONResponse({"detail": msg}, status_code=422)

    @app.exception_handler(RateLimitError)
    async def _too_many(request: Request, exc: RateLimitError) -> JSONResponse:
        log.info("%s %s rate limited: %s", request.method, request.url.path, exc)
        return JSONResponse(
            {"detail": exc.user_message}, status_code=429, headers={"Retry-After": str(exc.retry_after)}
        )

    @app.exception_handler(LyrixError)
    async def _lyrix(request: Request, exc: LyrixError) -> JSONResponse:
        log.warning("%s %s failed: %s", request.method, request.url.path, exc)
        return JSONResponse({"detail": exc.user_message}, status_code=400)

    @app.exception_handler(Exception)
    async def _crash(request: Request, exc: Exception) -> JSONResponse:
        if isinstance(exc, HTTPException):  # pragma: no cover - handled by FastAPI
            raise exc
        log.exception("%s %s crashed", request.method, request.url.path)
        return JSONResponse({"detail": GENERIC_ERROR}, status_code=500)

    return app


_app: FastAPI | None = None


def __getattr__(name: str) -> FastAPI:
    """``uvicorn lyrix.main:app`` builds the real app on first use, so importing
    this module (as the tests do) builds nothing."""
    global _app
    if name == "app":
        if _app is None:
            _app = create_app()
        return _app
    raise AttributeError(name)
