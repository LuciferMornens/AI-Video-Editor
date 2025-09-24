from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..services.registry import RunRecord, RunStatus, TRANSITION_MODES
from .common import PaginationMeta, StatusEnum

StatusMapper = {
    RunStatus.QUEUED: StatusEnum.QUEUED,
    RunStatus.RUNNING: StatusEnum.RUNNING,
    RunStatus.SUCCEEDED: StatusEnum.SUCCEEDED,
    RunStatus.FAILED: StatusEnum.FAILED,
    RunStatus.UNKNOWN: StatusEnum.UNKNOWN,
}

ArtifactURLBuilder = Callable[[str, str], Optional[str]]

MEDIA_TYPES = {
    "transcript": "application/json",
    "cuts": "application/json",
    "metadata": "application/json",
    "render": "video/mp4",
    "log": "text/plain",
    "clean_script": "text/plain",
    "llm_refine": "application/json",
    "transition_plan": "application/json",
    "qa_report": "application/json",
    "llm_metrics": "application/json",
}


def _safe_path(path: Optional[Path], working_dir: Path) -> Optional[str]:
    if path is None:
        return None
    try:
        resolved = path.expanduser().resolve()
        root = working_dir.expanduser().resolve()
        if str(resolved).startswith(str(root)):
            return str(resolved.relative_to(root))
        return str(resolved)
    except FileNotFoundError:
        return str(path)
    except ValueError:
        return str(path)


def _build_artifact_descriptors(
    record: RunRecord,
    working_dir: Path,
    builder: Optional[ArtifactURLBuilder],
) -> List["ArtifactInfo"]:
    descriptors: List[ArtifactInfo] = []
    for name, path in sorted(record.artifact_paths.items()):
        url = builder(record.run_id, name) if builder else None
        descriptors.append(
            ArtifactInfo(
                name=name,
                path=_safe_path(path, working_dir),
                url=str(url) if url is not None else None,
                media_type=MEDIA_TYPES.get(name),
            )
        )
    return descriptors


class ArtifactInfo(BaseModel):
    name: str
    path: Optional[str] = None
    url: Optional[str] = None
    media_type: Optional[str] = None

    model_config = ConfigDict(extra="forbid")


class RunOptionsModel(BaseModel):
    language: Optional[str] = None
    render: bool = True
    generate_titles: bool = True
    suggest_broll: bool = True
    video_path: Optional[str] = Field(default=None, description="Source video path (relative to working dir where possible).")
    transition_mode: Optional[str] = Field(
        default=None,
        description="Audio transition policy applied during render (fade, crossfade, smart).",
    )
    llm_refine: bool = True

    model_config = ConfigDict(extra="forbid")

    @classmethod
    def from_record(cls, record: RunRecord, working_dir: Path) -> "RunOptionsModel":
        return cls(
            language=record.options.language,
            render=record.options.render,
            generate_titles=record.options.generate_titles,
            suggest_broll=record.options.suggest_broll,
            video_path=_safe_path(record.options.video_path, working_dir),
            transition_mode=record.options.transition_mode,
            llm_refine=record.options.llm_refine,
        )


class RunSubmissionRequest(BaseModel):
    video_path: Path = Field(..., description="Absolute path to the source video file.")
    language: Optional[str] = Field(None, description="Optional language hint for transcription.")
    render: bool = True
    generate_titles: bool = True
    suggest_broll: bool = True
    run_id: Optional[str] = Field(
        default=None,
        description="Optional external run identifier (must match [A-Za-z0-9_-]{4,40}).",
    )
    transition_mode: Optional[str] = Field(
        default=None,
        description="Override audio transition policy for this run (fade, crossfade, or smart).",
    )
    llm_refine: Optional[bool] = Field(
        default=None,
        description="Set to false to skip LLM cut refinement and keep heuristic cuts only.",
    )

    model_config = ConfigDict(json_schema_extra={"required": ["video_path"]})

    @field_validator("run_id")
    @classmethod
    def _validate_run_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        if not RUN_ID_PATTERN.match(value):
            raise ValueError("run_id must match pattern [A-Za-z0-9_-]{4,40}")
        return value

    @field_validator("transition_mode")
    @classmethod
    def _validate_transition_mode(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        if value not in TRANSITION_MODES:
            allowed = ", ".join(sorted(TRANSITION_MODES))
            raise ValueError(f"transition_mode must be one of: {allowed}")
        return value


class RunSubmissionResponse(BaseModel):
    run_id: str
    status: StatusEnum
    submitted_at: datetime
    work_dir: Optional[str] = None
    links: Dict[str, str]

    model_config = ConfigDict(extra="forbid")

    @classmethod
    def from_record(
        cls,
        record: RunRecord,
        *,
        working_dir: Path,
        self_url: str,
        artifacts_url: str,
    ) -> "RunSubmissionResponse":
        return cls(
            run_id=record.run_id,
            status=StatusMapper.get(record.status, StatusEnum.UNKNOWN),
            submitted_at=record.submitted_at,
            work_dir=_safe_path(record.work_dir, working_dir),
            links={
                "self": str(self_url),
                "artifacts": str(artifacts_url),
            },
        )


class RunSummaryResponse(BaseModel):
    run_id: str
    status: StatusEnum
    submitted_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error: Optional[str] = None
    work_dir: Optional[str] = None
    artifacts: List[ArtifactInfo] = Field(default_factory=list)
    links: Dict[str, str]

    model_config = ConfigDict(extra="forbid")

    @classmethod
    def from_record(
        cls,
        record: RunRecord,
        *,
        working_dir: Path,
        self_url: str,
        artifacts_url: Optional[str] = None,
        artifact_url_builder: Optional[ArtifactURLBuilder] = None,
    ) -> "RunSummaryResponse":
        links = {k: str(v) for k, v in (("self", self_url), ("artifacts", artifacts_url)) if v}
        return cls(
            run_id=record.run_id,
            status=StatusMapper.get(record.status, StatusEnum.UNKNOWN),
            submitted_at=record.submitted_at,
            started_at=record.started_at,
            completed_at=record.completed_at,
            error=record.error,
            work_dir=_safe_path(record.work_dir, working_dir),
            artifacts=_build_artifact_descriptors(record, working_dir, artifact_url_builder),
            links=links,
        )


class RunDetailResponse(RunSummaryResponse):
    options: RunOptionsModel
    creative: Optional[Dict[str, Any]] = None
    cuts_summary: Optional[Dict[str, Any]] = None

    @classmethod
    def from_record(
        cls,
        record: RunRecord,
        *,
        working_dir: Path,
        self_url: str,
        artifacts_url: Optional[str] = None,
        artifact_url_builder: Optional[ArtifactURLBuilder] = None,
    ) -> "RunDetailResponse":
        summary = RunSummaryResponse.from_record(
            record,
            working_dir=working_dir,
            self_url=self_url,
            artifacts_url=artifacts_url,
            artifact_url_builder=artifact_url_builder,
        )
        return cls(
            **summary.model_dump(),
            options=RunOptionsModel.from_record(record, working_dir),
            creative=record.creative,
            cuts_summary=record.cuts_summary,
        )


class RunListResponse(BaseModel):
    pagination: PaginationMeta
    items: List[RunSummaryResponse]

    model_config = ConfigDict(extra="forbid")


__all__ = [
    "ArtifactInfo",
    "RunOptionsModel",
    "RunSubmissionRequest",
    "RunSubmissionResponse",
    "RunSummaryResponse",
    "RunDetailResponse",
    "RunListResponse",
    "MEDIA_TYPES",
]
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{4,40}$")
