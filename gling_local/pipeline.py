from __future__ import annotations

import json
import logging
import re
import string
import uuid
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import edit_logic, media
from .broll import BrollSuggester
from .config import PipelineConfig
from .llm import LLMClient, build_llm_client
from .logging_utils import configure_run_logger, log_blob
from .transcription import build_transcriber
from .transition_plan import load_transcript_words, write_transition_plan
from .types import CutSpan, PipelineArtifacts, TranscriptBundle, TranscriptWord

LOGGER = logging.getLogger(__name__)


_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{4,40}$")

_TOKEN_TRANSLATION = str.maketrans("", "", string.punctuation)
_TOKEN_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "for",
    "from",
    "has",
    "have",
    "i",
    "in",
    "is",
    "it",
    "just",
    "like",
    "now",
    "of",
    "on",
    "or",
    "so",
    "that",
    "the",
    "then",
    "there",
    "this",
    "to",
    "um",
    "uh",
    "we",
    "well",
    "you",
}
_TERMINAL_PUNCTUATION = {".", "!", "?", "…"}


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


def _cut_overlap(left: CutSpan, right: CutSpan) -> float:
    return max(0.0, min(left.end, right.end) - max(left.start, right.start))


def _merge_reasons(*reasons: str) -> str:
    tokens: set[str] = set()
    for reason in reasons:
        if not reason:
            continue
        tokens.update(token.strip() for token in reason.split(",") if token.strip())
    return ",".join(sorted(tokens)) if tokens else ""


def _dedupe_llm_cuts(cuts: List[CutSpan]) -> List[CutSpan]:
    if not cuts:
        return []

    deduped: List[CutSpan] = []
    for cut in sorted(cuts, key=lambda c: (c.start, c.end)):
        merged = False
        for idx, existing in enumerate(deduped):
            overlap = _cut_overlap(existing, cut)
            min_duration = min(existing.duration, cut.duration)
            if min_duration <= 0:
                continue
            coverage = overlap / min_duration
            if coverage >= 0.9 and abs(existing.start - cut.start) <= 0.05:
                deduped[idx] = CutSpan(
                    start=min(existing.start, cut.start),
                    end=max(existing.end, cut.end),
                    reason=_merge_reasons(existing.reason, cut.reason),
                    confidence=max(existing.confidence, cut.confidence),
                )
                merged = True
                break
        if not merged:
            deduped.append(
                CutSpan(
                    start=cut.start,
                    end=cut.end,
                    reason=cut.reason,
                    confidence=cut.confidence,
                )
            )
    return deduped


def _filter_llm_silence_duplicates(
    cuts: List[CutSpan],
    heuristics: List[CutSpan],
    coverage_threshold: float = 0.85,
    max_extension: float = 0.3,
) -> List[CutSpan]:
    if not cuts:
        return []
    filtered: List[CutSpan] = []
    for cut in cuts:
        cut_duration = cut.duration
        if cut_duration <= 0:
            continue
        is_silence = any(token.strip() == "silence" for token in cut.reason.split(","))
        if is_silence and heuristics:
            best_overlap = max((_cut_overlap(cut, h) for h in heuristics), default=0.0)
            coverage = best_overlap / cut_duration
            extension = cut_duration - best_overlap
            if coverage >= coverage_threshold and extension <= max_extension:
                continue
        filtered.append(cut)
    return filtered


def _normalize_token(text: str) -> str:
    token = text.strip().lower()
    if not token:
        return ""
    token = token.translate(_TOKEN_TRANSLATION)
    return token


def _collect_word_context(
    transcript: TranscriptBundle,
) -> Tuple[List[TranscriptWord], Counter[str]]:
    words = list(transcript.iter_words())
    counts: Counter[str] = Counter()
    for word in words:
        token = _normalize_token(word.text)
        if token:
            counts[token] += 1
    return words, counts


def _segment_before(transcript: TranscriptBundle, boundary: float) -> Optional[Tuple[float, float, str]]:
    previous = None
    for segment in transcript.segments:
        if segment.end <= boundary + 1e-6:
            previous = segment
        else:
            break
    if not previous:
        return None
    text = previous.text.strip()
    if not text:
        return None
    return previous.start, previous.end, text


def _ends_with_terminal(text: str) -> bool:
    stripped = text.rstrip()
    if not stripped:
        return False
    return stripped[-1] in _TERMINAL_PUNCTUATION


def _apply_llm_content_guards(
    cuts: List[CutSpan],
    transcript: TranscriptBundle,
    logger: Optional[logging.Logger] = None,
) -> List[CutSpan]:
    if not cuts:
        return []
    words, token_counts = _collect_word_context(transcript)
    if not words:
        return cuts

    filtered: List[CutSpan] = []
    for cut in cuts:
        cut_words = [
            word
            for word in words
            if not (word.end <= cut.start or word.start >= cut.end)
        ]
        if not cut_words:
            filtered.append(cut)
            continue

        segment_info = _segment_before(transcript, cut.start)
        if segment_info is not None:
            _, _, prev_text = segment_info
            if not _ends_with_terminal(prev_text):
                if logger:
                    logger.debug(
                        "Blocking LLM cut %.2f-%.2f (previous segment lacks terminal punctuation)",
                        cut.start,
                        cut.end,
                    )
                continue

        tokens_in_cut = []
        for word in cut_words:
            token = _normalize_token(word.text)
            if not token:
                continue
            if len(token) < 3 or token in _TOKEN_STOPWORDS:
                continue
            tokens_in_cut.append(token)

        has_unique_content = any(token_counts.get(token, 0) == 1 for token in tokens_in_cut)
        if has_unique_content:
            if logger:
                logger.debug(
                    "Blocking LLM cut %.2f-%.2f (unique token detected)",
                    cut.start,
                    cut.end,
                )
            continue

        filtered.append(cut)

    return filtered


def _llm_overlap_metrics(
    llm_cuts: List[CutSpan],
    heuristic_cuts: List[CutSpan],
) -> Tuple[float, float]:
    overlap_total = 0.0
    unique_total = 0.0
    for cut in llm_cuts:
        duration = cut.duration
        if duration <= 0:
            continue
        overlap = 0.0
        for heuristic_cut in heuristic_cuts:
            overlap += _cut_overlap(cut, heuristic_cut)
        overlap = min(overlap, duration)
        overlap_total += overlap
        unique_total += max(0.0, duration - overlap)
    return overlap_total, unique_total


def _llm_metrics_summary(
    llm_cuts: List[CutSpan],
    overlap_seconds: float,
    unique_seconds: float,
) -> Dict[str, float | int]:
    if not llm_cuts:
        return {
            "count": 0,
            "total_seconds": 0.0,
            "average_duration": 0.0,
            "min_duration": 0.0,
            "max_duration": 0.0,
            "average_confidence": 0.0,
            "overlap_seconds": overlap_seconds,
            "unique_seconds": unique_seconds,
            "unique_ratio": 0.0,
        }

    durations = [cut.duration for cut in llm_cuts]
    total_seconds = sum(durations)
    average_duration = total_seconds / len(llm_cuts)
    min_duration = min(durations)
    max_duration = max(durations)
    average_confidence = sum(cut.confidence for cut in llm_cuts) / len(llm_cuts)
    unique_ratio = unique_seconds / total_seconds if total_seconds > 0 else 0.0

    return {
        "count": len(llm_cuts),
        "total_seconds": total_seconds,
        "average_duration": average_duration,
        "min_duration": min_duration,
        "max_duration": max_duration,
        "average_confidence": average_confidence,
        "overlap_seconds": overlap_seconds,
        "unique_seconds": unique_seconds,
        "unique_ratio": unique_ratio,
    }


def _collect_safe_boundaries(
    transcript: TranscriptBundle,
    heuristic_cuts: List[CutSpan],
    pause_threshold: float,
) -> Dict[float, int]:
    pause_threshold = max(0.0, pause_threshold)

    def clamp(value: float) -> float:
        return max(0.0, min(transcript.duration, value))

    boundaries: Dict[float, int] = {}

    def register(value: float, priority: int) -> None:
        pos = clamp(value)
        existing = boundaries.get(pos)
        if existing is None or priority < existing:
            boundaries[pos] = priority

    register(0.0, 0)
    register(transcript.duration, 0)

    for segment in transcript.segments:
        register(segment.start, 0)
        register(segment.end, 0)

        prev_end: float | None = None
        for word in segment.words:
            word_start = clamp(word.start)
            word_end = clamp(word.end)
            register(word_start, 2)
            register(word_end, 2)
            if prev_end is not None:
                gap = word_start - prev_end
                if gap >= pause_threshold:
                    register(prev_end, 0)
                    register(word_start, 0)
            prev_end = word_end

    for cut in heuristic_cuts:
        register(cut.start, 0)
        register(cut.end, 0)

    return boundaries


def _snap_point(
    value: float,
    boundaries: Dict[float, int],
    slack: float,
    *,
    prefer_floor: bool,
) -> Optional[float]:
    candidates = [
        (pos, priority)
        for pos, priority in boundaries.items()
        if abs(pos - value) <= slack
    ]
    if not candidates:
        return None
    best_priority = min(priority for _, priority in candidates)
    positions = [pos for pos, priority in candidates if priority == best_priority]

    def score(pos: float) -> tuple[float, int, float]:
        direction_penalty = 0
        if prefer_floor:
            direction_penalty = 0 if pos <= value else 1
        else:
            direction_penalty = 0 if pos >= value else 1
        return (abs(pos - value), direction_penalty, pos if prefer_floor else -pos)

    return min(positions, key=score)


def _snap_llm_cuts(
    cuts: List[CutSpan],
    transcript: TranscriptBundle,
    heuristic_cuts: List[CutSpan],
    slack: float,
    pause_threshold: float,
    logger: Optional[logging.Logger] = None,
) -> List[CutSpan]:
    if not cuts:
        return []
    if slack is None or slack < 0:
        return [
            CutSpan(start=cut.start, end=cut.end, reason=cut.reason, confidence=cut.confidence)
            for cut in cuts
        ]
    slack = max(0.0, slack)
    boundaries = _collect_safe_boundaries(transcript, heuristic_cuts, pause_threshold)
    snapped: List[CutSpan] = []
    for cut in cuts:
        start = _snap_point(cut.start, boundaries, slack, prefer_floor=True)
        end = _snap_point(cut.end, boundaries, slack, prefer_floor=False)
        if start is None:
            if logger:
                logger.debug(
                    "Keeping original LLM start %.2f (no boundary within ±%.2fs)",
                    cut.start,
                    slack,
                )
            start = cut.start
        if end is None:
            if logger:
                logger.debug(
                    "Keeping original LLM end %.2f (no boundary within ±%.2fs)",
                    cut.end,
                    slack,
                )
            end = cut.end
        if end - start <= 0.05:
            if logger:
                logger.debug(
                    "Skipping near-zero cut after snapping: %.2f-%.2f → %.2f-%.2f",
                    cut.start,
                    cut.end,
                    start,
                    end,
                )
            continue
        snapped.append(
            CutSpan(
                start=start,
                end=end,
                reason=cut.reason,
                confidence=cut.confidence,
            )
        )
    return snapped


def _coalesce_llm_cuts(cuts: List[CutSpan]) -> List[CutSpan]:
    if not cuts:
        return []
    ordered = sorted(cuts, key=lambda cut: (cut.start, cut.end))
    merged: List[CutSpan] = [CutSpan(
        start=ordered[0].start,
        end=ordered[0].end,
        reason=ordered[0].reason,
        confidence=ordered[0].confidence,
    )]
    for cut in ordered[1:]:
        current = merged[-1]
        if cut.start <= current.end + 1e-3:
            current.end = max(current.end, cut.end)
            current.reason = _merge_reasons(current.reason, cut.reason)
            current.confidence = max(current.confidence, cut.confidence)
        else:
            merged.append(
                CutSpan(
                    start=cut.start,
                    end=cut.end,
                    reason=cut.reason,
                    confidence=cut.confidence,
                )
            )
    return merged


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
                "utterance_id": segment.utterance_id,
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
        audio_transition_mode: Optional[str] = None,
        llm_refine: Optional[bool] = None,
    ) -> PipelineArtifacts:
        effective_run_id = _normalize_run_id(run_id)
        base_dir = self.config.working_dir / effective_run_id
        if run_id is not None and base_dir.exists() and any(base_dir.iterdir()):
            raise FileExistsError(f"Run directory already exists: {base_dir}")
        transition_mode = audio_transition_mode or self.config.audio_transition_mode
        llm_enabled = self.config.llm_cut_refine if llm_refine is None else bool(llm_refine)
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
        audio_path = media.extract_audio(
            staged_video,
            paths["audio"],
            sample_rate=self.config.transcription_audio_sample_rate,
            channels=self.config.transcription_audio_channels,
            sample_format=self.config.transcription_audio_format,
        )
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
        if filler_cuts and self.config.filler_waveform_expand:
            filler_cuts = edit_logic.refine_filler_cuts_with_audio(
                transcript,
                audio_path,
                filler_cuts,
                self.config,
                logger=run_logger,
            )
        pause_cuts = edit_logic.detect_pause_cuts(transcript, self.config)
        if pause_cuts and self.config.pause_waveform_validate:
            pause_cuts = edit_logic.refine_pause_cuts_with_audio(
                audio_path,
                pause_cuts,
                self.config,
                logger=run_logger,
            )
        run_logger.debug(
            "Filler cuts=%d total=%.2fs", len(filler_cuts), sum(c.duration for c in filler_cuts)
        )
        run_logger.debug(
            "Pause cuts=%d total=%.2fs", len(pause_cuts), sum(c.duration for c in pause_cuts)
        )
        heuristic_cuts = edit_logic.merge_cuts(filler_cuts, pause_cuts)
        if self.config.min_keep_duration_sec > 0:
            heuristic_cuts = edit_logic.filter_short_keep_cuts(
                heuristic_cuts,
                transcript.duration,
                self.config.min_keep_duration_sec,
                run_logger,
            )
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
        if llm_enabled and forced_filler_cuts:
            llm_transcript = edit_logic.remove_spans_from_transcript(transcript, forced_filler_cuts)
        llm_candidate_cuts: List[CutSpan] = [
            cut for cut in heuristic_cuts if cut not in forced_filler_cuts
        ]
        semantic_candidates = edit_logic.merge_cuts(
            edit_logic.detect_redundant_take_candidates(llm_transcript, self.config),
            edit_logic.detect_rambling_candidates(llm_transcript, self.config),
        )
        if semantic_candidates:
            run_logger.debug(
                "Semantic candidate windows=%d total=%.2fs",
                len(semantic_candidates),
                sum(c.duration for c in semantic_candidates),
            )
            llm_candidate_cuts.extend(semantic_candidates)

        branding_candidates = edit_logic.detect_protected_term_mispronunciations(
            transcript, self.config
        )
        if branding_candidates:
            run_logger.debug(
                "Branding candidate windows=%d total=%.2fs",
                len(branding_candidates),
                sum(c.duration for c in branding_candidates),
            )
            llm_candidate_cuts.extend(branding_candidates)

        utterance_windows = edit_logic.build_utterance_windows(
            llm_transcript,
            self.config.deepgram_utterance_window_min_duration,
        )
        if utterance_windows:
            run_logger.debug(
                "Utterance candidate windows=%d total=%.2fs",
                len(utterance_windows),
                sum(c.duration for c in utterance_windows),
            )
            llm_candidate_cuts.extend(utterance_windows)

        if llm_candidate_cuts:
            run_logger.debug(
                "Reference candidate cuts=%d total=%.2fs",
                len(llm_candidate_cuts),
                sum(c.duration for c in llm_candidate_cuts),
            )
        run_logger.info(
            "Heuristic cuts merged=%d total_removed=%.2fs",
            len(heuristic_cuts),
            sum(cut.duration for cut in heuristic_cuts),
        )

        heuristic_cuts_path = media.export_cut_list(
            heuristic_cuts, paths["artifacts"] / "heuristic_cuts.json"
        )
        run_logger.debug("Stored heuristic cuts at %s", heuristic_cuts_path)

        final_cuts = heuristic_cuts
        used_llm = False
        llm_dump_file: Optional[Path] = None
        clean_script_path: Optional[Path] = None
        decision_clean_script: Optional[str] = None
        llm_cut_path: Optional[Path] = None
        llm_cuts: List[CutSpan] = []
        llm_overlap_sec = 0.0
        llm_unique_sec = 0.0
        llm_metrics_data: Dict[str, object] = _llm_metrics_summary(llm_cuts, llm_overlap_sec, llm_unique_sec)

        if llm_enabled and self.config.llm_provider != "none":
            try:
                decision = self.llm.refine_cuts(llm_transcript, llm_candidate_cuts, self.config)
                if decision.raw_prompt:
                    log_blob(run_logger, "LLM cut prompt", decision.raw_prompt, self.config.log_max_chars)
                if decision.raw_response:
                    log_blob(run_logger, "LLM cut response", decision.raw_response, self.config.log_max_chars)
                llm_cuts = decision.cuts or []
                llm_cuts = _dedupe_llm_cuts(llm_cuts)
                llm_cuts = _filter_llm_silence_duplicates(llm_cuts, heuristic_cuts)
                llm_cuts = _snap_llm_cuts(
                    llm_cuts,
                    transcript,
                    heuristic_cuts,
                    self.config.llm_window_slack_sec,
                    self.config.llm_pause_boundary_sec,
                    run_logger,
                )
                llm_cuts = _apply_llm_content_guards(llm_cuts, transcript, run_logger)
                llm_cuts = _coalesce_llm_cuts(llm_cuts)
                llm_overlap_sec, llm_unique_sec = _llm_overlap_metrics(llm_cuts, heuristic_cuts)
                llm_metrics_data = _llm_metrics_summary(llm_cuts, llm_overlap_sec, llm_unique_sec)
                if llm_cuts:
                    llm_cut_path = media.export_cut_list(
                        llm_cuts, paths["artifacts"] / "llm_cuts.json"
                    )
                    run_logger.debug("Stored LLM cuts at %s", llm_cut_path)
                combined_cuts = llm_cuts + heuristic_cuts
                final_cuts = edit_logic.merge_cuts(combined_cuts)
                used_llm = bool(llm_cuts)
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
                llm_cuts = []
                llm_overlap_sec = 0.0
                llm_unique_sec = 0.0
                llm_metrics_data = _llm_metrics_summary(llm_cuts, llm_overlap_sec, llm_unique_sec)

        cuts = final_cuts
        cuts_path = paths["artifacts"] / "cuts.json"
        media.export_cut_list(cuts, cuts_path)
        run_logger.info(
            "Final cuts=%d total_removed=%.2fs", len(cuts), sum(c.duration for c in cuts)
        )

        word_bounds = [(word.start, word.end) for word in transcript.iter_words()]
        keep_segments = media.compute_keep_segments(
            cuts,
            transcript.duration,
            word_boundaries=word_bounds,
        )
        run_logger.info("Keep segments=%d", len(keep_segments))
        rendered_path: Optional[Path] = None
        qa_metrics: Dict[str, object] = {}
        if render:
            run_logger.info("Rendering output video …")
            rendered_path = paths["artifacts"] / f"{video_path.stem}_cut.mp4"
            transition_debug: List[Dict[str, object]] = []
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
                transition_mode=transition_mode,
                audio_fade_default_sec=self.config.audio_fade_default_sec,
                audio_crossfade_sec=self.config.audio_crossfade_sec,
                audio_transition_min_clip_ratio=self.config.audio_transition_min_clip_ratio,
                audio_loudness_match=self.config.audio_loudness_match,
                audio_transition_curve=self.config.audio_transition_curve,
                audio_fade_fallback_sec=self.config.audio_fade_fallback_sec,
                audio_fade_micro_crossfade_sec=self.config.audio_fade_micro_crossfade_sec,
                audio_loudness_normalize=self.config.audio_loudness_normalize,
                audio_loudness_target=self.config.loudness_target_lufs,
                audio_loudness_lra=self.config.audio_loudness_norm_lra,
                audio_loudness_true_peak=self.config.audio_loudness_norm_true_peak,
                transition_debug=transition_debug,
            )
            run_logger.info("Rendered video → %s", rendered_path)

            if transition_debug:
                transcript_words = load_transcript_words(transcript_path)
                plan_path = paths["artifacts"] / "transition_plan.json"
                write_transition_plan(
                    plan_path,
                    transition_debug,
                    transcript_words,
                    mode=transition_mode,
                )
                run_logger.debug("Stored transition plan at %s", plan_path)

            loudness_metrics = media.measure_audio_loudness(rendered_path)
            integrated = loudness_metrics.get("integrated_lufs", float("nan"))
            lra = loudness_metrics.get("lra", float("nan"))
            true_peak = loudness_metrics.get("true_peak_dbfs", float("nan"))
            target = self.config.loudness_target_lufs
            max_dev = self.config.loudness_max_deviation
            max_lra = self.config.loudness_max_lra
            within_loudness = (
                integrated == integrated
                and abs(integrated - target) <= max_dev
            )
            within_lra = lra == lra and lra <= max_lra
            qa_metrics["audio_loudness"] = {
                "integrated_lufs": integrated,
                "target_lufs": target,
                "within_tolerance": within_loudness,
                "max_deviation": max_dev,
                "loudness_range": lra,
                "loudness_range_limit": max_lra,
                "within_lra": within_lra,
                "true_peak_dbfs": true_peak,
            }
            if not within_loudness or not within_lra:
                run_logger.warning(
                    "Render loudness out of bounds (I=%.2f LUFS, LRA=%.2f)",
                    integrated,
                    lra,
                )

        config_snapshot = self.config.model_dump(mode="json")
        config_snapshot["audio_transition_mode"] = transition_mode
        config_snapshot["llm_cut_refine_effective"] = llm_enabled

        metadata: Dict[str, object] = {
            "run_id": effective_run_id,
            "config": config_snapshot,
            "keep_segments": keep_segments,
            "cuts": {
                "heuristic": {
                    "total_seconds": sum(c.duration for c in heuristic_cuts),
                    "count": len(heuristic_cuts),
                    "path": str(heuristic_cuts_path),
                },
                "forced_filler": {
                    "total_seconds": sum(c.duration for c in forced_filler_cuts),
                    "count": len(forced_filler_cuts),
                },
                "llm": {
                    "total_seconds": sum(c.duration for c in llm_cuts),
                    "count": len(llm_cuts),
                    "path": str(llm_cut_path) if llm_cut_path else None,
                    "engaged": used_llm,
                    "configured": llm_enabled,
                    "overlap_seconds": llm_overlap_sec,
                    "unique_seconds": llm_unique_sec,
                },
                "final": {
                    "total_seconds": sum(c.duration for c in cuts),
                    "count": len(cuts),
                    "path": str(cuts_path),
                },
            },
            "clean_script": {
                "path": str(clean_script_path) if clean_script_path else None,
                "excerpt": (decision_clean_script[:500] if decision_clean_script else None),
            },
            "artifacts": {
                "log_path": str(paths["artifacts"] / "pipeline.log"),
                "llm_refine_dump": str(llm_dump_file) if llm_dump_file else None,
                "clean_script_path": str(clean_script_path) if clean_script_path else None,
            },
        }
        if qa_metrics:
            qa_path = paths["artifacts"] / "qa_report.json"
            qa_path.write_text(json.dumps(qa_metrics, indent=2))
            run_logger.debug("Stored QA report at %s", qa_path)
            metadata["quality"] = {"metrics": qa_metrics, "path": str(qa_path)}
        else:
            metadata["quality"] = {"metrics": {}, "path": None}

        llm_metrics_path = paths["artifacts"] / "llm_metrics.json"
        llm_metrics_path.write_text(json.dumps(llm_metrics_data, indent=2))
        metadata.setdefault("cuts", {}).setdefault("llm", {})["metrics_path"] = str(llm_metrics_path)
        run_logger.debug("Stored LLM metrics at %s", llm_metrics_path)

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
