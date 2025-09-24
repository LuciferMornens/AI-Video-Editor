from __future__ import annotations

import logging
from typing import List

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import FileResponse

from ..dependencies import get_config, get_registry
from ..exceptions import APIError
from ..services.registry import RunRegistry
from ..schemas import (
    ArtifactInfo,
    MEDIA_TYPES,
    PaginationMeta,
    RunDetailResponse,
    RunListResponse,
    RunSubmissionRequest,
    RunSubmissionResponse,
    RunSummaryResponse,
)

LOGGER = logging.getLogger(__name__)

router = APIRouter(prefix="/runs", tags=["runs"])


def _artifact_url_builder(request: Request):
    return lambda run_id, name: request.url_for("download_run_artifact", run_id=run_id, artifact_name=name)


@router.post("", response_model=RunSubmissionResponse, status_code=202, name="create_run")
async def submit_run(
    payload: RunSubmissionRequest,
    request: Request,
    registry: RunRegistry = Depends(get_registry),
):
    if not payload.video_path.is_absolute():
        raise APIError(400, "invalid_request", "video_path must be absolute")

    try:
        record = await registry.submit_run(
            payload.video_path,
            language=payload.language,
            render=payload.render,
            generate_titles=payload.generate_titles,
            suggest_broll=payload.suggest_broll,
            run_id=payload.run_id,
            transition_mode=payload.transition_mode,
            llm_refine=payload.llm_refine,
        )
    except FileNotFoundError as exc:
        raise APIError(404, "video_not_found", str(exc)) from exc
    except ValueError as exc:
        raise APIError(400, "invalid_request", str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive logging
        LOGGER.exception("Failed to submit run: %s", exc)
        raise APIError(500, "submission_failed", "Failed to submit run") from exc

    config = get_config(request)
    self_url = request.url_for("get_run_detail", run_id=record.run_id)
    artifacts_url = request.url_for("list_run_artifacts", run_id=record.run_id)
    return RunSubmissionResponse.from_record(
        record,
        working_dir=config.working_dir,
        self_url=self_url,
        artifacts_url=artifacts_url,
    )


@router.get("", response_model=RunListResponse, name="list_runs")
async def list_runs(
    request: Request,
    page: int = Query(1, ge=1, description="Page number (1-indexed)."),
    page_size: int = Query(20, ge=1, le=100, description="Number of items per page."),
    registry: RunRegistry = Depends(get_registry),
):
    total, records = await registry.list_runs(page=page, page_size=page_size)
    config = get_config(request)
    artifact_builder = _artifact_url_builder(request)
    items: List[RunSummaryResponse] = []
    for record in records:
        items.append(
            RunSummaryResponse.from_record(
                record,
                working_dir=config.working_dir,
                self_url=request.url_for("get_run_detail", run_id=record.run_id),
                artifacts_url=request.url_for("list_run_artifacts", run_id=record.run_id),
                artifact_url_builder=artifact_builder,
            )
        )
    pagination = PaginationMeta.create(total=total, page=page, page_size=page_size)
    return RunListResponse(pagination=pagination, items=items)


@router.get("/{run_id}", response_model=RunDetailResponse, name="get_run_detail")
async def get_run_detail(run_id: str, request: Request, registry: RunRegistry = Depends(get_registry)):
    try:
        record = await registry.get_run(run_id)
    except KeyError as exc:
        raise APIError(404, "run_not_found", f"Run {run_id} not found") from exc
    config = get_config(request)
    return RunDetailResponse.from_record(
        record,
        working_dir=config.working_dir,
        self_url=request.url_for("get_run_detail", run_id=run_id),
        artifacts_url=request.url_for("list_run_artifacts", run_id=run_id),
        artifact_url_builder=_artifact_url_builder(request),
    )


@router.get("/{run_id}/artifacts", response_model=List[ArtifactInfo], name="list_run_artifacts")
async def list_run_artifacts(run_id: str, request: Request, registry: RunRegistry = Depends(get_registry)):
    try:
        record = await registry.get_run(run_id)
    except KeyError as exc:
        raise APIError(404, "run_not_found", f"Run {run_id} not found") from exc
    config = get_config(request)
    detail = RunDetailResponse.from_record(
        record,
        working_dir=config.working_dir,
        self_url=request.url_for("get_run_detail", run_id=run_id),
        artifacts_url=request.url_for("list_run_artifacts", run_id=run_id),
        artifact_url_builder=_artifact_url_builder(request),
    )
    return detail.artifacts


@router.get("/{run_id}/transcript", name="get_run_transcript")
async def get_run_transcript(run_id: str, registry: RunRegistry = Depends(get_registry)):
    try:
        path = await registry.resolve_artifact(run_id, "transcript")
    except KeyError as exc:
        raise APIError(404, "run_not_found", f"Run {run_id} not found") from exc
    except ValueError as exc:
        raise APIError(400, "invalid_artifact", str(exc)) from exc
    except FileNotFoundError as exc:
        raise APIError(404, "artifact_not_found", f"Transcript for run {run_id} not found") from exc
    except PermissionError as exc:
        raise APIError(403, "artifact_forbidden", str(exc)) from exc
    return FileResponse(path, media_type=MEDIA_TYPES.get("transcript", "application/json"), filename=path.name)


@router.get("/{run_id}/artifacts/{artifact_name}", name="download_run_artifact")
async def download_run_artifact(run_id: str, artifact_name: str, registry: RunRegistry = Depends(get_registry)):
    try:
        path = await registry.resolve_artifact(run_id, artifact_name)
    except KeyError as exc:
        raise APIError(404, "run_not_found", f"Run {run_id} not found") from exc
    except ValueError as exc:
        raise APIError(400, "invalid_artifact", str(exc)) from exc
    except FileNotFoundError as exc:
        raise APIError(404, "artifact_not_found", f"Artifact '{artifact_name}' for run {run_id} not found") from exc
    except PermissionError as exc:
        raise APIError(403, "artifact_forbidden", str(exc)) from exc
    media_type = MEDIA_TYPES.get(artifact_name, "application/octet-stream")
    return FileResponse(path, media_type=media_type, filename=path.name)


__all__ = ["router"]
