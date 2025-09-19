from __future__ import annotations

from pathlib import Path

import anyio
from fastapi.testclient import TestClient

import api.app
from api.app import create_app
from api.services.registry import RunRegistry, RunStatus
from gling_local.config import PipelineConfig
from tests._stubs import StubPipelineOrchestrator


def test_registry_rebuilds_from_disk(tmp_path: Path, monkeypatch) -> None:
    working_dir = tmp_path / "runs"
    config = PipelineConfig(working_dir=working_dir)
    orchestrator = StubPipelineOrchestrator(config)

    seed_video = tmp_path / "seed.mp4"
    seed_video.write_text("video")
    orchestrator.run(seed_video, run_id="seed123")

    monkeypatch.setattr(api.app.PipelineConfig, "from_env", classmethod(lambda cls: config))
    monkeypatch.setattr(api.app, "PipelineOrchestrator", lambda _: orchestrator)

    app = create_app()
    with TestClient(app, backend="asyncio") as client:
        registry: RunRegistry = app.state.registry
        listing = client.get("/api/v1/runs")
        assert listing.status_code == 200
        items = listing.json()["items"]
        assert any(item["run_id"] == "seed123" for item in items)

        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["working_dir"]["run_count"] >= 1

        # Ensure the seeded run remains marked as succeeded after a rescan.
        registry_snapshot = client.app.state.registry

    # After shutdown, the registry instance should still load from disk without errors.
    anyio.run(registry_snapshot.refresh_from_disk)
    record = anyio.run(registry_snapshot.get_run, "seed123")
    assert record.status == RunStatus.SUCCEEDED
