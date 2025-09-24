from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Optional

from gling_local.config import PipelineConfig
from gling_local.types import PipelineArtifacts, TranscriptBundle


class StubPipelineOrchestrator:
    """Lightweight pipeline orchestrator used in tests."""

    def __init__(self, config: PipelineConfig, fail_on: Optional[str] = None) -> None:
        self.config = config
        self.fail_on = fail_on

    def run(
        self,
        video_path: Path,
        *,
        language: Optional[str] = None,
        render: bool = True,
        generate_titles: bool = True,
        suggest_broll: bool = True,
        run_id: Optional[str] = None,
        audio_transition_mode: Optional[str] = None,
        llm_refine: Optional[bool] = None,
    ) -> PipelineArtifacts:
        if self.fail_on and self.fail_on in video_path.name:
            raise RuntimeError("forced failure")

        assigned = run_id or uuid.uuid4().hex[:8]
        base_dir = self.config.working_dir / assigned
        artifact_dir = base_dir / "artifacts"
        transcript_dir = base_dir / "transcripts"
        audio_dir = base_dir / "audio"
        input_dir = base_dir / "input"
        for path in (artifact_dir, transcript_dir, audio_dir, input_dir):
            path.mkdir(parents=True, exist_ok=True)

        staged_video = input_dir / video_path.name
        staged_video.write_text("video")

        transcript_data = {
            "language": language or "en",
            "segments": [],
        }
        transcript_path = transcript_dir / "transcript.json"
        transcript_path.write_text(json.dumps(transcript_data))

        cuts_path = artifact_dir / "cuts.json"
        cuts_path.write_text(json.dumps({"cuts": []}))

        log_path = artifact_dir / "pipeline.log"
        log_path.write_text("log")

        clean_script_path = artifact_dir / "clean_script.txt"
        clean_script_path.write_text("clean")

        transition_plan_path = artifact_dir / "transition_plan.json"
        transition_plan_path.write_text(
            json.dumps(
                {
                    "mode": audio_transition_mode or self.config.audio_transition_mode,
                    "segments": [],
                }
            )
        )

        qa_report_path = artifact_dir / "qa_report.json"
        qa_report_path.write_text(json.dumps({"audio_loudness": {}}))

        llm_metrics_path = artifact_dir / "llm_metrics.json"
        llm_metrics_path.write_text(json.dumps({"count": 0}))

        render_path = None
        if render:
            render_path = artifact_dir / f"{video_path.stem}_cut.mp4"
            render_path.write_bytes(b"render")

        effective_llm = self.config.llm_cut_refine if llm_refine is None else bool(llm_refine)

        config_snapshot = self.config.model_dump(mode="json")
        config_snapshot["audio_transition_mode"] = audio_transition_mode or self.config.audio_transition_mode
        config_snapshot["llm_cut_refine_effective"] = effective_llm

        metadata = {
            "run_id": assigned,
            "config": config_snapshot,
            "keep_segments": [],
            "cuts": {
                "final_count": 0,
                "llm": {"engaged": False, "configured": effective_llm},
            },
            "artifacts": {
                "log_path": str(log_path),
                "clean_script_path": str(clean_script_path),
                "llm_refine_dump": None,
            },
            "creative": {"titles": [{"text": "Example", "provider": "none"}]},
            "transcript": {"language": language or "en"},
        }
        metadata_path = artifact_dir / "metadata.json"
        metadata_path.write_text(json.dumps(metadata))

        audio_path = audio_dir / "audio.wav"
        audio_path.write_bytes(b"audio")

        transcript_bundle = TranscriptBundle(duration=1.0, language=language or "en", segments=[])
        return PipelineArtifacts(
            run_id=assigned,
            work_dir=base_dir,
            audio_path=audio_path,
            transcript_path=transcript_path,
            transcript=transcript_bundle,
            cuts=[],
            rendered_video=render_path,
            metadata_path=metadata_path,
        )


__all__ = ["StubPipelineOrchestrator"]
