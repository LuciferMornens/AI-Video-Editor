from __future__ import annotations

from fastapi import Request

from gling_local.config import PipelineConfig
from gling_local.pipeline import PipelineOrchestrator

from .services.registry import RunRegistry


def get_config(request: Request) -> PipelineConfig:
    config = getattr(request.app.state, "config", None)
    if not config:
        raise RuntimeError("PipelineConfig not initialised on app state")
    return config


def get_orchestrator(request: Request) -> PipelineOrchestrator:
    orchestrator = getattr(request.app.state, "orchestrator", None)
    if not orchestrator:
        raise RuntimeError("PipelineOrchestrator not initialised on app state")
    return orchestrator


def get_registry(request: Request) -> RunRegistry:
    registry = getattr(request.app.state, "registry", None)
    if not registry:
        raise RuntimeError("RunRegistry not initialised on app state")
    return registry


__all__ = ["get_config", "get_orchestrator", "get_registry"]
