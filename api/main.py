from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from gling_local.config import PipelineConfig
from gling_local.pipeline import PipelineOrchestrator

app = FastAPI(title="Gling Local Clone")
config = PipelineConfig.from_env()
orchestrator = PipelineOrchestrator(config)


class ProcessRequest(BaseModel):
    video_path: Path
    language: Optional[str] = None
    render: bool = True
    generate_titles: bool = True
    suggest_broll: bool = True


class ProcessResponse(BaseModel):
    run_id: str
    work_dir: Path
    transcript_path: Path
    cuts_path: Path
    rendered_path: Optional[Path]
    metadata_path: Optional[Path]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/process", response_model=ProcessResponse)
async def process(request: ProcessRequest) -> ProcessResponse:
    if not request.video_path.exists():
        raise HTTPException(status_code=404, detail="video_path not found")

    artifacts = await asyncio.to_thread(
        orchestrator.run,
        request.video_path,
        language=request.language,
        render=request.render,
        generate_titles=request.generate_titles,
        suggest_broll=request.suggest_broll,
    )

    return ProcessResponse(
        run_id=artifacts.run_id,
        work_dir=artifacts.work_dir,
        transcript_path=artifacts.transcript_path,
        cuts_path=artifacts.work_dir / "artifacts" / "cuts.json",
        rendered_path=artifacts.rendered_video,
        metadata_path=artifacts.metadata_path,
    )
