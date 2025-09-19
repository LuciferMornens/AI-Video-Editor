from __future__ import annotations

import importlib.metadata
from typing import Any, Dict

from fastapi import APIRouter, Depends, Request

from ..dependencies import get_config, get_registry
from ..exceptions import APIError

router = APIRouter(prefix="/health", tags=["health"])


def _safe_version() -> str:
    try:
        return importlib.metadata.version("gling-local")
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0"


@router.get("", name="health_check")
async def health_check(request: Request):
    config = get_config(request)
    registry = get_registry(request)
    try:
        queue_depth = await registry.queue_depth()
        total_runs, _ = await registry.list_runs(page=1, page_size=1)
    except Exception as exc:  # pragma: no cover - defensive path
        raise APIError(503, "registry_unavailable", "Failed to query run registry", details=str(exc)) from exc

    working_dir = config.working_dir
    snapshot: Dict[str, Any] = {
        "status": "ok",
        "version": _safe_version(),
        "queue_depth": queue_depth,
        "working_dir": {
            "path": str(working_dir),
            "exists": working_dir.exists(),
            "run_count": total_runs,
        },
        "config": {
            "transcription_provider": config.transcription_provider,
            "llm_provider": config.llm_provider,
            "broll_provider": config.broll_provider,
            "log_level": config.log_level,
        },
    }
    return snapshot


__all__ = ["router"]
