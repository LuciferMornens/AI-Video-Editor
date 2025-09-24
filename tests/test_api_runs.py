from __future__ import annotations

import time
from pathlib import Path
from typing import Tuple

import pytest
from fastapi.testclient import TestClient

import api.app
from api.app import create_app
from api.services.registry import RunRegistry
from gling_local.config import PipelineConfig
from tests._stubs import StubPipelineOrchestrator


@pytest.fixture
def api_client(tmp_path: Path, monkeypatch) -> Tuple[TestClient, RunRegistry]:
    working_dir = tmp_path / "runs"
    config = PipelineConfig(working_dir=working_dir)

    monkeypatch.setattr(api.app.PipelineConfig, "from_env", classmethod(lambda cls: config))
    monkeypatch.setattr(api.app, "PipelineOrchestrator", StubPipelineOrchestrator)

    app = create_app()
    with TestClient(app, backend="asyncio") as client:
        registry: RunRegistry = app.state.registry
        yield client, registry


def test_submit_run_and_retrieve_artifacts(api_client: Tuple[TestClient, RunRegistry], tmp_path: Path) -> None:
    client, _ = api_client

    video = tmp_path / "clip.mp4"
    video.write_text("video")

    response = client.post(
        "/api/v1/runs",
        json={
            "video_path": str(video),
            "language": "en",
            "render": True,
            "generate_titles": True,
            "suggest_broll": True,
        },
    )
    assert response.status_code == 202
    payload = response.json()
    run_id = payload["run_id"]
    assert payload["status"] == "queued"
    assert "self" in payload["links"]

    detail_json = _wait_for_status(client, run_id, "succeeded")
    assert detail_json["options"]["llm_refine"] is True
    assert any(artifact["name"] == "transcript" for artifact in detail_json["artifacts"])

    artifacts_list = client.get(f"/api/v1/runs/{run_id}/artifacts")
    assert artifacts_list.status_code == 200
    artifact_names = {item["name"] for item in artifacts_list.json()}
    assert {"transcript", "cuts", "metadata"}.issubset(artifact_names)

    cuts_resp = client.get(f"/api/v1/runs/{run_id}/artifacts/cuts")
    assert cuts_resp.status_code == 200
    assert cuts_resp.headers["content-type"].startswith("application/json")

    transcript_resp = client.get(f"/api/v1/runs/{run_id}/transcript")
    assert transcript_resp.status_code == 200
    assert transcript_resp.headers["content-type"].startswith("application/json")

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    health_json = health.json()
    assert health_json["status"] == "ok"
    assert health_json["queue_depth"] == 0


def test_submit_run_without_llm(api_client: Tuple[TestClient, RunRegistry], tmp_path: Path) -> None:
    client, _ = api_client

    video = tmp_path / "plain.mp4"
    video.write_text("video")

    response = client.post(
        "/api/v1/runs",
        json={
            "video_path": str(video),
            "llm_refine": False,
        },
    )
    assert response.status_code == 202
    run_id = response.json()["run_id"]

    detail_json = _wait_for_status(client, run_id, "succeeded")
    assert detail_json["options"]["llm_refine"] is False


def test_submission_errors(api_client: Tuple[TestClient, RunRegistry], tmp_path: Path) -> None:
    client, _ = api_client

    missing_resp = client.post(
        "/api/v1/runs",
        json={
            "video_path": str(tmp_path / "nope.mp4"),
        },
    )
    assert missing_resp.status_code == 404
    error_payload = missing_resp.json()
    assert error_payload["code"] == "video_not_found"

    invalid_resp = client.get("/api/v1/runs/unknown/artifacts/cuts")
    assert invalid_resp.status_code == 404
    invalid_json = invalid_resp.json()
    assert invalid_json["code"] == "run_not_found"


def test_listing_order(api_client: Tuple[TestClient, RunRegistry], tmp_path: Path) -> None:
    client, _ = api_client

    first_video = tmp_path / "first.mp4"
    second_video = tmp_path / "second.mp4"
    first_video.write_text("video")
    second_video.write_text("video")

    first_resp = client.post("/api/v1/runs", json={"video_path": str(first_video)})
    second_resp = client.post("/api/v1/runs", json={"video_path": str(second_video)})
    first_id = first_resp.json()["run_id"]
    second_id = second_resp.json()["run_id"]

    _wait_for_status(client, first_id, "succeeded")
    _wait_for_status(client, second_id, "succeeded")

    listing = client.get("/api/v1/runs?page=1&page_size=10")
    assert listing.status_code == 200
    items = listing.json()["items"]
    ids = [item["run_id"] for item in items]
    assert ids[0] == second_id
    assert first_id in ids


def _wait_for_status(client: TestClient, run_id: str, expected: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    last_payload: dict | None = None
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/runs/{run_id}")
        if response.status_code == 200:
            payload = response.json()
            last_payload = payload
            if payload["status"] == expected:
                return payload
        time.sleep(0.05)
    if last_payload is not None:
        raise AssertionError(f"Run {run_id} did not reach status '{expected}'. Last payload: {last_payload}")
    raise AssertionError(f"Run {run_id} not found while waiting for status '{expected}'")
