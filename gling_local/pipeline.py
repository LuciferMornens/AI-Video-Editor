from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

from . import edit_logic, media
from .broll import BrollSuggester
from .config import PipelineConfig
from .llm import LLMClient, build_llm_client
from .logging_utils import configure_run_logger, log_blob
from .transcription import build_transcriber
from .types import CutSpan, PipelineArtifacts, TranscriptBundle

LOGGER = logging.getLogger(__name__)


_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{4,40}$")


def _normalize_run_id(value: Optional[str]) -> str:
    """Return a filesystem-safe run identifier."""

    if value is None:
        return uuid.uuid4().hex[:10]

    candidate = value.strip()
    if not candidate:
        raise ValueError("run_id cannot be empty or whitespace")
    if not _RUN_ID_PATTERN.match(candidate):
        raise ValueError(
            "run_id must contain 4-40 characters limited to letters, numbers, underscores, or hyphens"
        )
    return candidate


def transcript_to_json(transcript: TranscriptBundle) -> Dict[str, object]:
    return {
        "duration": transcript.duration,
        "language": transcript.language,
        "segments": [
            {
                "start": segment.start,
                "end": segment.end,
                "text": segment.text,
                "speaker": segment.speaker,
                "words": [
                    {
                        "start": word.start,
                        "end": word.end,
                        "text": word.text,
                        "confidence": word.confidence,
                    }
                    for word in segment.words
                ],
            }
            for segment in transcript.segments
        ],
    }


class PipelineOrchestrator:
    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.transcriber = build_transcriber(self.config)
        self.llm: LLMClient = build_llm_client(self.config)
        self.broll_suggester = BrollSuggester(self.config)

    def run(
        self,
        video_path: Path,
        language: Optional[str] = None,
        render: bool = True,
        generate_titles: bool = True,
        suggest_broll: bool = True,
        run_id: Optional[str] = None,
    ) -> PipelineArtifacts:
        effective_run_id = _normalize_run_id(run_id)
        base_dir = self.config.working_dir / effective_run_id
        if run_id is not None and base_dir.exists() and any(base_dir.iterdir()):
            raise FileExistsError(f"Run directory already exists: {base_dir}")
        paths = {
            "input": base_dir / "input",
            "audio": base_dir / "audio",
            "transcripts": base_dir / "transcripts",
            "artifacts": base_dir / "artifacts",
        }
        for path in paths.values():
            path.mkdir(parents=True, exist_ok=True)

        run_logger = configure_run_logger(
            effective_run_id,
            paths["artifacts"] / "pipeline.log",
            self.config.log_level,
            self.config.log_to_stdout,
        )
        run_logger.info("Starting pipeline for %s", video_path)

        # Persist original video copy for reproducibility.
        staged_video = paths["input"] / video_path.name
        if video_path != staged_video:
            staged_video.write_bytes(video_path.read_bytes())
        run_logger.debug("Original video staged at %s", staged_video)

        run_logger.info("Extracting audio …")
        audio_path = media.extract_audio(staged_video, paths["audio"])
        run_logger.info("Audio extracted → %s", audio_path)

        run_logger.info("Transcribing …")
        transcript = self.transcriber.transcribe(audio_path, language=language)
        run_logger.info(
            "Transcription done: duration=%.2fs segments=%d words=%d language=%s",
            transcript.duration,
            len(transcript.segments),
            sum(len(seg.words) for seg in transcript.segments),
            transcript.language,
        )
        transcript_preview = "\n".join(segment.text for segment in transcript.segments[:5])
        log_blob(run_logger, "Transcript preview", transcript_preview, self.config.log_max_chars)

        transcript_json = transcript_to_json(transcript)
        transcript_path = paths["transcripts"] / "transcript.json"
        transcript_path.write_text(json.dumps(transcript_json, indent=2))
        run_logger.debug("Transcript saved at %s", transcript_path)

        # Persist human-readable transcripts for inspection/debugging.
        transcript_plain = "\n".join(
            segment.text.strip() for segment in transcript.segments if segment.text.strip()
        )
        plain_path = paths["transcripts"] / "original_transcript.txt"
        plain_path.write_text(transcript_plain)
        run_logger.debug("Plain transcript saved at %s", plain_path)

        stamped_lines: List[str] = []
        for segment in transcript.segments:
            text = segment.text.strip()
            if not text:
                continue
            stamped_lines.append(f"[{segment.start:.2f}-{segment.end:.2f}] {text}")
        provider_label = self.config.transcription_provider.replace(" ", "_")
        provider_path = paths["transcripts"] / f"{provider_label}_transcript.txt"
        provider_path.write_text("\n".join(stamped_lines))
        run_logger.debug("Provider transcript saved at %s", provider_path)

        run_logger.info("Computing heuristic cut list …")
        filler_cuts = edit_logic.detect_filler_cuts(transcript, self.config)
        pause_cuts = edit_logic.detect_pause_cuts(transcript, self.config)
        run_logger.debug(
            "Filler cuts=%d total=%.2fs", len(filler_cuts), sum(c.duration for c in filler_cuts)
        )
        run_logger.debug(
            "Pause cuts=%d total=%.2fs", len(pause_cuts), sum(c.duration for c in pause_cuts)
        )
        heuristic_cuts = edit_logic.merge_cuts(filler_cuts, pause_cuts)
        forced_filler_cuts: List[CutSpan] = []
        for cut in heuristic_cuts:
            tokens = {token.strip() for token in cut.reason.split(",")}
            if any(token.startswith("filler") for token in tokens):
                forced_filler_cuts.append(cut)
        if forced_filler_cuts:
            run_logger.debug(
                "Forced filler cuts=%d total=%.2fs",
                len(forced_filler_cuts),
                sum(c.duration for c in forced_filler_cuts),
            )
        llm_transcript = transcript
        if forced_filler_cuts:
            llm_transcript = edit_logic.remove_spans_from_transcript(transcript, forced_filler_cuts)
        llm_candidate_cuts: List[CutSpan] = [
            cut for cut in heuristic_cuts if cut not in forced_filler_cuts
        ]
        if llm_candidate_cuts:
            run_logger.debug(
                "Reference heuristic cuts (non-forced)=%d total=%.2fs",
                len(llm_candidate_cuts),
                sum(c.duration for c in llm_candidate_cuts),
            )
        run_logger.info(
            "Heuristic cuts merged=%d total_removed=%.2fs",
            len(heuristic_cuts),
            sum(cut.duration for cut in heuristic_cuts),
        )

        final_cuts = heuristic_cuts
        used_llm = False
        llm_dump_file: Optional[Path] = None
        clean_script_path: Optional[Path] = None
        decision_clean_script: Optional[str] = None

        if self.config.llm_cut_refine and self.config.llm_provider != "none":
            try:
                decision = self.llm.refine_cuts(llm_transcript, [], self.config)
                if decision.raw_prompt:
                    log_blob(run_logger, "LLM cut prompt", decision.raw_prompt, self.config.log_max_chars)
                if decision.raw_response:
                    log_blob(run_logger, "LLM cut response", decision.raw_response, self.config.log_max_chars)
                llm_cuts = decision.cuts or []
                combined_cuts = llm_cuts + heuristic_cuts
                final_cuts = edit_logic.merge_cuts(combined_cuts)
                used_llm = bool(decision.cuts)
                if decision.clean_script:
                    clean_script_path = paths["artifacts"] / "clean_script.txt"
                    clean_script_path.write_text(decision.clean_script)
                    run_logger.debug("Stored cleaned script at %s", clean_script_path)
                    log_blob(
                        run_logger,
                        "Clean script preview",
                        decision.clean_script,
                        self.config.log_max_chars,
                    )
                    decision_clean_script = decision.clean_script
                if decision.cuts:
                    run_logger.info(
                        "LLM refined cuts=%d total_removed=%.2fs",
                        len(final_cuts),
                        sum(c.duration for c in final_cuts),
                    )
                else:
                    run_logger.warning("LLM returned no cuts; falling back to heuristics")
                if self.config.log_store_llm and (decision.raw_prompt or decision.raw_response):
                    llm_dump_file = paths["artifacts"] / "llm_refine.json"
                    llm_dump_file.write_text(
                        json.dumps(
                            {
                                "prompt": decision.raw_prompt,
                                "response": decision.raw_response,
                            },
                            indent=2,
                        )
                    )
                    run_logger.debug("Stored LLM interaction at %s", llm_dump_file)
            except Exception as exc:  # pragma: no cover - defensive logging
                run_logger.exception("LLM cut refinement failed: %s", exc)
                final_cuts = heuristic_cuts
                used_llm = False

        cuts = final_cuts
        cuts_path = paths["artifacts"] / "cuts.json"
        media.export_cut_list(cuts, cuts_path)
        run_logger.info(
            "Final cuts=%d total_removed=%.2fs", len(cuts), sum(c.duration for c in cuts)
        )

        keep_segments = media.compute_keep_segments(cuts, transcript.duration)
        run_logger.info("Keep segments=%d", len(keep_segments))
        rendered_path: Optional[Path] = None
        if render:
            run_logger.info("Rendering output video …")
            rendered_path = paths["artifacts"] / f"{video_path.stem}_cut.mp4"
            media.render_video_with_cuts(
                staged_video,
                keep_segments,
                rendered_path,
                codec=self.config.render_video_codec,
                audio_codec=self.config.render_audio_codec,
                crf=self.config.render_video_crf,
                preset=self.config.render_video_preset,
                audio_bitrate=self.config.render_audio_bitrate,
                pix_fmt=self.config.render_pix_fmt,
                transition_mode=self.config.audio_transition_mode,
                audio_fade_default_sec=self.config.audio_fade_default_sec,
                audio_crossfade_sec=self.config.audio_crossfade_sec,
                audio_transition_min_clip_ratio=self.config.audio_transition_min_clip_ratio,
                audio_loudness_match=self.config.audio_loudness_match,
                audio_transition_curve=self.config.audio_transition_curve,
            )
            run_logger.info("Rendered video → %s", rendered_path)

        metadata: Dict[str, object] = {
            "run_id": effective_run_id,
            "config": self.config.model_dump(mode="json"),
            "keep_segments": keep_segments,
            "cuts": {
                "heuristic_total_seconds": sum(c.duration for c in heuristic_cuts),
                "heuristic_count": len(heuristic_cuts),
                "final_total_seconds": sum(c.duration for c in cuts),
                "final_count": len(cuts),
                "llm_refinement": used_llm,
            },
            "artifacts": {
                "log_path": str(paths["artifacts"] / "pipeline.log"),
                "llm_refine_dump": str(llm_dump_file) if llm_dump_file else None,
                "clean_script_path": str(clean_script_path) if clean_script_path else None,
            },
        }

        run_logger.info("Generating creative assists …")
        llm_payload: Dict[str, object] = {}
        if decision_clean_script:
            llm_payload["clean_script"] = {
                "path": str(clean_script_path) if clean_script_path else None,
                "excerpt": decision_clean_script[:500],
            }
        if generate_titles:
            titles = [asdict(resp) for resp in self.llm.suggest_titles(transcript)]
            llm_payload["titles"] = titles
            log_blob(
                run_logger,
                "LLM titles response",
                "\n".join(resp["text"] for resp in titles),
                self.config.log_max_chars,
            )
        if suggest_broll:
            llm_responses = self.llm.suggest_broll(transcript)
            # Flatten the provider response to queries then call suggester.
            queries_text = "\n".join(resp.text for resp in llm_responses)
            log_blob(run_logger, "LLM b-roll response", queries_text, self.config.log_max_chars)
            assets = self.broll_suggester.suggest(queries_text)
            llm_payload["broll"] = [asdict(asset) for asset in assets]
        metadata["creative"] = llm_payload

        metadata_path = paths["artifacts"] / "metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2))
        run_logger.info("Pipeline complete. Metadata → %s", metadata_path)

        return PipelineArtifacts(
            run_id=effective_run_id,
            work_dir=base_dir,
            audio_path=audio_path,
            transcript_path=transcript_path,
            transcript=transcript,
            cuts=cuts,
            rendered_video=rendered_path,
            metadata_path=metadata_path,
        )


__all__ = ["PipelineOrchestrator", "transcript_to_json"]
