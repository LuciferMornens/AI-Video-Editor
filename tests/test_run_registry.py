from __future__ import annotations

import anyio
from pathlib import Path

from api.services.registry import RunRegistry, RunStatus
from gling_local.config import PipelineConfig
from tests._stubs import StubPipelineOrchestrator


def test_submit_run_success(tmp_path: Path) -> None:
    async def scenario() -> None:
        working_dir = tmp_path / "runs"
        config = PipelineConfig(working_dir=working_dir)
        orchestrator = StubPipelineOrchestrator(config)
        registry = RunRegistry(orchestrator, config)

        video_file = tmp_path / "source.mp4"
        video_file.write_text("src")

        record = await registry.submit_run(video_file, language="en", transition_mode="smart")
        assert record.status == RunStatus.QUEUED

        finalized = await registry.wait_for_completion(record.run_id)
        assert finalized.status == RunStatus.SUCCEEDED
        assert finalized.work_dir and finalized.work_dir.exists()
        assert "transcript" in finalized.artifact_paths
        assert finalized.options.transition_mode == "smart"
        assert finalized.options.llm_refine is True
        assert "transition_plan" in finalized.artifact_paths
        transcript_path = await registry.resolve_artifact(record.run_id, "transcript")
        assert transcript_path.exists()
        transition_plan_path = await registry.resolve_artifact(record.run_id, "transition_plan")
        assert transition_plan_path.exists()
        assert await registry.queue_depth() == 0

    anyio.run(scenario)


def test_submit_run_can_disable_llm(tmp_path: Path) -> None:
    async def scenario() -> None:
        working_dir = tmp_path / "runs"
        config = PipelineConfig(working_dir=working_dir)
        orchestrator = StubPipelineOrchestrator(config)
        registry = RunRegistry(orchestrator, config)

        video_file = tmp_path / "plain.mp4"
        video_file.write_text("src")

        record = await registry.submit_run(video_file, llm_refine=False)
        finalized = await registry.wait_for_completion(record.run_id)
        assert finalized.status == RunStatus.SUCCEEDED
        assert finalized.options.llm_refine is False

    anyio.run(scenario)


def test_submit_run_failure(tmp_path: Path) -> None:
    async def scenario() -> None:
        working_dir = tmp_path / "runs"
        config = PipelineConfig(working_dir=working_dir)
        orchestrator = StubPipelineOrchestrator(config, fail_on="fail")
        registry = RunRegistry(orchestrator, config)

        video_file = tmp_path / "fail.mp4"
        video_file.write_text("src")

        record = await registry.submit_run(video_file)
        finalized = await registry.wait_for_completion(record.run_id)
        assert finalized.status == RunStatus.FAILED
        assert finalized.error

    anyio.run(scenario)


def test_refresh_from_disk(tmp_path: Path) -> None:
    async def scenario() -> None:
        working_dir = tmp_path / "runs"
        config = PipelineConfig(working_dir=working_dir)
        orchestrator = StubPipelineOrchestrator(config)

        video_file = tmp_path / "seed.mp4"
        video_file.write_text("seed")
        orchestrator.run(video_file, run_id="persisted", audio_transition_mode="crossfade")

        registry = RunRegistry(orchestrator, config)
        await registry.refresh_from_disk()
        record = await registry.get_run("persisted")
        assert record.status == RunStatus.SUCCEEDED
        assert record.artifact_paths["metadata"].exists()
        assert record.options.transition_mode == "crossfade"

    anyio.run(scenario)


def test_resolve_artifact_guardrails(tmp_path: Path) -> None:
    async def scenario() -> None:
        working_dir = tmp_path / "runs"
        config = PipelineConfig(working_dir=working_dir)
        orchestrator = StubPipelineOrchestrator(config)
        registry = RunRegistry(orchestrator, config)

        video_file = tmp_path / "source.mp4"
        video_file.write_text("src")

        record = await registry.submit_run(video_file)
        await registry.wait_for_completion(record.run_id)

        try:
            await registry.resolve_artifact(record.run_id, "unknown")
        except ValueError as exc:
            assert "Unsupported artifact" in str(exc)
        else:
            raise AssertionError("Expected ValueError for unsupported artifact")

        cuts_path = await registry.resolve_artifact(record.run_id, "cuts")
        cuts_path.unlink()
        try:
            await registry.resolve_artifact(record.run_id, "cuts")
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("Expected FileNotFoundError when artifact missing")

    anyio.run(scenario)


def test_resolve_artifact_rejects_escape(tmp_path: Path) -> None:
    async def scenario() -> None:
        working_dir = tmp_path / "runs"
        config = PipelineConfig(working_dir=working_dir)
        orchestrator = StubPipelineOrchestrator(config)
        registry = RunRegistry(orchestrator, config)

        video_file = tmp_path / "source.mp4"
        video_file.write_text("src")

        record = await registry.submit_run(video_file)
        await registry.wait_for_completion(record.run_id)

        outside = tmp_path / "outside.txt"
        outside.write_text("escape")
        registry._records[record.run_id].artifact_paths["transcript"] = outside

        try:
            await registry.resolve_artifact(record.run_id, "transcript")
        except PermissionError:
            return
        raise AssertionError("Expected PermissionError for path escape")

    anyio.run(scenario)
