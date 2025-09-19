from __future__ import annotations

import logging
import importlib.metadata
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from gling_local.config import PipelineConfig
from gling_local.pipeline import PipelineOrchestrator

from .exceptions import APIError
from .routes import health, runs
from .schemas import ErrorResponse
from .services import RunRegistry

LOGGER = logging.getLogger(__name__)


def _app_version() -> str:
    try:
        return importlib.metadata.version("gling-local")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover - fallback path
        return "0.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    config = PipelineConfig.from_env()
    orchestrator = PipelineOrchestrator(config)
    registry = RunRegistry(orchestrator, config)

    app.state.config = config
    app.state.orchestrator = orchestrator
    app.state.registry = registry

    LOGGER.info("Refreshing run registry from disk at startup")
    await registry.refresh_from_disk()
    try:
        yield
    finally:
        LOGGER.info("Application shutdown")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Gling Local API",
        version=_app_version(),
        description="REST interface for the local gling pipeline.",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    @app.exception_handler(APIError)
    async def handle_api_error(request: Request, exc: APIError) -> JSONResponse:
        payload = ErrorResponse(code=exc.code, message=exc.message, details=exc.details)
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:  # pragma: no cover - fallback path
        LOGGER.exception("Unhandled error on %s %s: %s", request.method, request.url, exc)
        payload = ErrorResponse(code="internal_error", message="Internal server error")
        return JSONResponse(status_code=500, content=payload.model_dump())

    app.include_router(runs.router, prefix="/api/v1")
    app.include_router(health.router, prefix="/api/v1")

    return app


app = create_app()


__all__ = ["app", "create_app"]
