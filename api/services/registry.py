from __future__ import annotations

import asyncio
import copy
import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from gling_local.config import PipelineConfig
from gling_local.pipeline import PipelineOrchestrator
from gling_local.types import PipelineArtifacts

LOGGER = logging.getLogger(__name__)

TRANSITION_MODES = {"fade", "crossfade", "smart"}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class RunStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNKNOWN = "unknown"


@dataclass(slots=True)
class RunOptions:
    video_path: Path
    language: Optional[str]
    render: bool
    generate_titles: bool
    suggest_broll: bool
    transition_mode: Optional[str]
    llm_refine: bool


@dataclass(slots=True)
class RunRecord:
    run_id: str
    status: RunStatus
    options: RunOptions
    submitted_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error: Optional[str] = None
    work_dir: Optional[Path] = None
    artifact_paths: Dict[str, Path] = field(default_factory=dict)
    metadata: Optional[Dict[str, Any]] = None
    creative: Optional[Dict[str, Any]] = None
    cuts_summary: Optional[Dict[str, Any]] = None

    def snapshot(self) -> "RunRecord":
        return copy.deepcopy(self)


class RunRegistry:
    """Central coordinator for pipeline runs and artifact discovery."""

    SUPPORTED_ARTIFACTS = {
        "transcript",
        "cuts",
        "metadata",
        "render",
        "log",
        "clean_script",
        "llm_refine",
        "transition_plan",
        "qa_report",
        "llm_metrics",
    }

    def __init__(self, orchestrator: PipelineOrchestrator, config: PipelineConfig) -> None:
        self._orchestrator = orchestrator
        self._config = config
        self._records: Dict[str, RunRecord] = {}
        self._tasks: Dict[str, asyncio.Task[None]] = {}
        self._lock = asyncio.Lock()
        self._working_dir = config.working_dir
        self._working_dir.mkdir(parents=True, exist_ok=True)

    async def submit_run(
        self,
        video_path: Path,
        *,
        language: Optional[str] = None,
        render: bool = True,
        generate_titles: bool = True,
        suggest_broll: bool = True,
        run_id: Optional[str] = None,
        transition_mode: Optional[str] = None,
        llm_refine: Optional[bool] = None,
    ) -> RunRecord:
        resolved_video = video_path.expanduser().resolve()
        if not resolved_video.exists():
            raise FileNotFoundError(f"Video path does not exist: {resolved_video}")
        if not resolved_video.is_file():
            raise ValueError(f"Video path must be a file: {resolved_video}")
        if transition_mode and transition_mode not in TRANSITION_MODES:
            raise ValueError(
                f"transition_mode must be one of {sorted(TRANSITION_MODES)}"
            )

        async with self._lock:
            assigned_run_id = run_id or self._generate_run_id()
            if assigned_run_id in self._records:
                raise ValueError(f"run_id already exists: {assigned_run_id}")
            effective_llm = self._config.llm_cut_refine if llm_refine is None else bool(llm_refine)
            options = RunOptions(
                video_path=resolved_video,
                language=language,
                render=render,
                generate_titles=generate_titles,
                suggest_broll=suggest_broll,
                transition_mode=transition_mode or self._config.audio_transition_mode,
                llm_refine=effective_llm,
            )
            record = RunRecord(
                run_id=assigned_run_id,
                status=RunStatus.QUEUED,
                options=options,
                submitted_at=_utcnow(),
            )
            self._records[assigned_run_id] = record

        task = asyncio.create_task(self._execute_run(record))
        self._tasks[assigned_run_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(assigned_run_id, None))
        LOGGER.info("Run %s queued for execution", assigned_run_id)
        return record.snapshot()

    async def _execute_run(self, record: RunRecord) -> None:
        await self._mark_running(record)
        try:
            artifacts = await asyncio.to_thread(
                self._orchestrator.run,
                record.options.video_path,
                language=record.options.language,
                render=record.options.render,
                generate_titles=record.options.generate_titles,
                suggest_broll=record.options.suggest_broll,
                run_id=record.run_id,
                audio_transition_mode=record.options.transition_mode,
                llm_refine=record.options.llm_refine,
            )
            await self._mark_succeeded(record, artifacts)
        except Exception as exc:  # pragma: no cover - defensive logging path
            await self._mark_failed(record, exc)

    async def _mark_running(self, record: RunRecord) -> None:
        async with self._lock:
            record.status = RunStatus.RUNNING
            record.started_at = _utcnow()
        LOGGER.info("Run %s started", record.run_id)

    async def _mark_succeeded(self, record: RunRecord, artifacts: PipelineArtifacts) -> None:
        metadata = self._load_metadata(artifacts.metadata_path)
        artifact_paths = self._collect_artifacts(
            artifacts.work_dir,
            artifacts.transcript_path,
            artifacts.metadata_path,
            artifacts.rendered_video,
            metadata,
        )
        completed_at = _utcnow()
        async with self._lock:
            record.status = RunStatus.SUCCEEDED
            record.completed_at = completed_at
            record.error = None
            record.work_dir = artifacts.work_dir
            record.artifact_paths = artifact_paths
            record.metadata = metadata
            record.creative = metadata.get("creative") if metadata else None
            record.cuts_summary = metadata.get("cuts") if metadata else None
        LOGGER.info("Run %s succeeded", record.run_id)

    async def _mark_failed(self, record: RunRecord, exc: Exception) -> None:
        completed_at = _utcnow()
        async with self._lock:
            record.status = RunStatus.FAILED
            record.completed_at = completed_at
            record.error = str(exc)
        LOGGER.exception("Run %s failed: %s", record.run_id, exc)

    async def refresh_from_disk(self) -> None:
        discovered: Dict[str, RunRecord] = {}
        if not self._working_dir.exists():
            return
        for run_dir in self._working_dir.iterdir():
            if not run_dir.is_dir():
                continue
            metadata_path = run_dir / "artifacts" / "metadata.json"
            if not metadata_path.exists():
                continue
            try:
                metadata = json.loads(metadata_path.read_text())
            except json.JSONDecodeError:
                LOGGER.warning("Skipping corrupt metadata: %s", metadata_path)
                continue
            record = self._record_from_metadata(run_dir, metadata_path, metadata)
            discovered[record.run_id] = record

        async with self._lock:
            for run_id, record in discovered.items():
                existing = self._records.get(run_id)
                if existing and existing.status in {RunStatus.QUEUED, RunStatus.RUNNING}:
                    existing.work_dir = record.work_dir
                    existing.artifact_paths = record.artifact_paths
                    existing.metadata = record.metadata
                    existing.creative = record.creative
                    existing.cuts_summary = record.cuts_summary
                    continue
                self._records[run_id] = record

    async def get_run(self, run_id: str) -> RunRecord:
        async with self._lock:
            record = self._records.get(run_id)
            if not record:
                raise KeyError(run_id)
            return record.snapshot()

    async def list_runs(self, page: int = 1, page_size: int = 20) -> Tuple[int, List[RunRecord]]:
        if page < 1:
            raise ValueError("page must be >= 1")
        if page_size < 1:
            raise ValueError("page_size must be >= 1")
        async with self._lock:
            ordered = sorted(self._records.values(), key=lambda r: r.submitted_at, reverse=True)
            total = len(ordered)
            start = (page - 1) * page_size
            end = start + page_size
            slice_records = ordered[start:end]
            return total, [record.snapshot() for record in slice_records]

    async def wait_for_completion(self, run_id: str) -> RunRecord:
        task = self._tasks.get(run_id)
        if task:
            await task
        return await self.get_run(run_id)

    async def resolve_artifact(self, run_id: str, name: str) -> Path:
        if name not in self.SUPPORTED_ARTIFACTS:
            raise ValueError(f"Unsupported artifact: {name}")
        record = await self.get_run(run_id)
        path = record.artifact_paths.get(name)
        if not path:
            raise FileNotFoundError(f"Artifact '{name}' not found for run {run_id}")
        resolved = path.expanduser().resolve()
        working_root = self._working_dir.expanduser().resolve()
        if not self._is_within_working_root(resolved, working_root):
            raise PermissionError("Artifact path escapes working directory")
        if not resolved.exists():
            raise FileNotFoundError(f"Artifact path missing: {resolved}")
        return resolved

    @staticmethod
    def _is_within_working_root(candidate: Path, working_root: Path) -> bool:
        """Check that candidate path stays under working_root after resolution."""
        try:
            candidate.relative_to(working_root)
        except ValueError:
            return False
        return True

    async def queue_depth(self) -> int:
        async with self._lock:
            return sum(1 for record in self._records.values() if record.status in {RunStatus.QUEUED, RunStatus.RUNNING})

    def _generate_run_id(self) -> str:
        while True:
            candidate = uuid.uuid4().hex[:12]
            if candidate not in self._records:
                return candidate

    def _collect_artifacts(
        self,
        work_dir: Path,
        transcript_path: Path,
        metadata_path: Optional[Path],
        rendered_path: Optional[Path],
        metadata: Optional[Dict[str, Any]],
    ) -> Dict[str, Path]:
        artifact_dir = work_dir / "artifacts"
        collection: Dict[str, Path] = {}

        if transcript_path.exists():
            collection["transcript"] = transcript_path

        cuts_path = artifact_dir / "cuts.json"
        if cuts_path.exists():
            collection["cuts"] = cuts_path

        if metadata_path and metadata_path.exists():
            collection["metadata"] = metadata_path

        if rendered_path and rendered_path.exists():
            collection["render"] = rendered_path
        elif artifact_dir.exists():
            for candidate in artifact_dir.glob("*.mp4"):
                collection["render"] = candidate
                break

        log_path = artifact_dir / "pipeline.log"
        if log_path.exists():
            collection["log"] = log_path

        transition_plan_path = artifact_dir / "transition_plan.json"
        if transition_plan_path.exists():
            collection["transition_plan"] = transition_plan_path

        qa_report_path = artifact_dir / "qa_report.json"
        if qa_report_path.exists():
            collection["qa_report"] = qa_report_path

        llm_metrics_path = artifact_dir / "llm_metrics.json"
        if llm_metrics_path.exists():
            collection["llm_metrics"] = llm_metrics_path

        meta_artifacts = metadata.get("artifacts") if metadata else {}
        clean_script = meta_artifacts.get("clean_script_path")
        if clean_script:
            clean_path = Path(clean_script)
            if clean_path.exists():
                collection["clean_script"] = clean_path

        llm_refine = meta_artifacts.get("llm_refine_dump")
        if llm_refine:
            dump_path = Path(llm_refine)
            if dump_path.exists():
                collection["llm_refine"] = dump_path

        return collection

    def _load_metadata(self, metadata_path: Optional[Path]) -> Optional[Dict[str, Any]]:
        if not metadata_path or not metadata_path.exists():
            return None
        try:
            return json.loads(metadata_path.read_text())
        except json.JSONDecodeError:
            LOGGER.warning("Failed to parse metadata at %s", metadata_path)
            return None

    def _record_from_metadata(
        self,
        run_dir: Path,
        metadata_path: Path,
        metadata: Dict[str, Any],
    ) -> RunRecord:
        run_id = metadata.get("run_id") or run_dir.name
        submitted_at = datetime.fromtimestamp(metadata_path.stat().st_mtime, tz=timezone.utc)
        transcript_section = metadata.get("transcript") or {}
        transcript_path = run_dir / "transcripts" / "transcript.json"
        rendered_path = self._discover_rendered(run_dir)
        cuts_section = metadata.get("cuts") or {}
        llm_section = cuts_section.get("llm") or {}
        llm_configured = llm_section.get("configured")
        if llm_configured is None:
            llm_configured = (metadata.get("config") or {}).get("llm_cut_refine_effective")
        if llm_configured is None:
            llm_configured = self._config.llm_cut_refine

        options = RunOptions(
            video_path=self._discover_input_video(run_dir),
            language=transcript_section.get("language"),
            render=True,
            generate_titles=True,
            suggest_broll=True,
            transition_mode=(metadata.get("config") or {}).get("audio_transition_mode"),
            llm_refine=bool(llm_configured),
        )
        record = RunRecord(
            run_id=run_id,
            status=RunStatus.SUCCEEDED,
            options=options,
            submitted_at=submitted_at,
            started_at=submitted_at,
            completed_at=submitted_at,
            work_dir=run_dir,
            artifact_paths={},
            metadata=metadata,
            creative=metadata.get("creative"),
            cuts_summary=metadata.get("cuts"),
        )
        record.artifact_paths = self._collect_artifacts(
            run_dir,
            transcript_path,
            metadata_path,
            rendered_path,
            metadata,
        )
        return record

    def _discover_input_video(self, run_dir: Path) -> Path:
        input_dir = run_dir / "input"
        if input_dir.exists():
            for child in input_dir.iterdir():
                if child.is_file():
                    return child.resolve()
        return run_dir.resolve()

    def _discover_rendered(self, run_dir: Path) -> Optional[Path]:
        artifact_dir = run_dir / "artifacts"
        if not artifact_dir.exists():
            return None
        for candidate in sorted(artifact_dir.glob("*.mp4")):
            if candidate.is_file():
                return candidate
        return None


__all__ = ["RunRegistry", "RunRecord", "RunStatus", "RunOptions", "TRANSITION_MODES"]
