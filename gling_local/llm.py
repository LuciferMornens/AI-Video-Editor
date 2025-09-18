from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import List, Optional

from .config import PipelineConfig
from .types import CutSpan, TranscriptBundle

LOGGER = logging.getLogger(__name__)


def _parse_json_payload(text: str) -> dict[str, object] | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str | None = None


@dataclass
class LLMCutDecision:
    cuts: List[CutSpan]
    clean_script: Optional[str] = None
    raw_prompt: Optional[str] = None
    raw_response: Optional[str] = None


class LLMClient:
    def suggest_titles(self, transcript: TranscriptBundle, num_options: int = 3) -> List[LLMResponse]:
        raise NotImplementedError

    def suggest_broll(self, transcript: TranscriptBundle, num_options: int = 5) -> List[LLMResponse]:
        raise NotImplementedError

    def refine_cuts(
        self,
        transcript: TranscriptBundle,
        existing_cuts: List[CutSpan],
        config: PipelineConfig,
    ) -> LLMCutDecision:
        raise NotImplementedError


class NullLLMClient(LLMClient):
    def suggest_titles(self, transcript: TranscriptBundle, num_options: int = 3) -> List[LLMResponse]:
        summary = transcript.segments[0].text if transcript.segments else "Untitled"
        title = summary.strip().capitalize()[:80]
        return [LLMResponse(text=title or "Untitled Video", provider="none")]

    def suggest_broll(self, transcript: TranscriptBundle, num_options: int = 5) -> List[LLMResponse]:
        keywords = {
            token.lower()
            for segment in transcript.segments
            for token in segment.text.split()
            if len(token) > 4
        }
        joined = ", ".join(sorted(list(keywords))[:num_options])
        return [LLMResponse(text=joined, provider="none")]

    def refine_cuts(
        self,
        transcript: TranscriptBundle,
        existing_cuts: List[CutSpan],
        config: PipelineConfig,
    ) -> LLMCutDecision:
        return LLMCutDecision(cuts=existing_cuts, clean_script=None)


class OpenAILLMClient(LLMClient):
    def __init__(self, api_key: str, model: Optional[str]) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model or "gpt-4o"

    def _chat(self, prompt: str, system: str) -> str:
        response = self.client.responses.create(
            model=self.model,
            input=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        )
        return response.output_text

    def suggest_titles(self, transcript: TranscriptBundle, num_options: int = 3) -> List[LLMResponse]:
        transcript_text = "\n".join(segment.text for segment in transcript.segments[:10])
        prompt = (
            "You are generating compelling YouTube titles. "
            f"Provide {num_options} punchy options in bullet form.\n\nTranscript excerpt:\n{transcript_text}"
        )
        text = self._chat(prompt, "You optimize for clarity and click-through while avoiding clickbait.")
        return [LLMResponse(text=text, provider="openai", model=self.model)]

    def suggest_broll(self, transcript: TranscriptBundle, num_options: int = 5) -> List[LLMResponse]:
        transcript_text = "\n".join(segment.text for segment in transcript.segments[:15])
        prompt = (
            "Extract key visual concepts for b-roll. Return a JSON array of search queries "
            f"(max {num_options}) sorted by narrative order.\n\nTranscript excerpt:\n{transcript_text}"
        )
        text = self._chat(prompt, "You are a video producer generating descriptive search queries.")
        return [LLMResponse(text=text, provider="openai", model=self.model)]

    def refine_cuts(
        self,
        transcript: TranscriptBundle,
        existing_cuts: List[CutSpan],
        config: PipelineConfig,
    ) -> LLMCutDecision:
        transcript_lines: List[str] = []
        for segment in transcript.segments:
            text = segment.text.strip()
            if not text:
                continue
            transcript_lines.append(f"[{segment.start:.2f}-{segment.end:.2f}] {text}")

        transcript_text = "\n".join(transcript_lines)
        limit = max(1000, config.llm_transcript_max_chars)
        was_truncated = False
        if len(transcript_text) > limit:
            transcript_text = transcript_text[:limit]
            transcript_text += "\n...[TRUNCATED]"
            was_truncated = True

        candidate_lines: List[str] = []
        for idx, cut in enumerate(existing_cuts, start=1):
            candidate_lines.append(
                f"{idx}. {{\"start\": {cut.start:.2f}, \"end\": {cut.end:.2f}, \"reason\": \"{cut.reason}\"}}"
            )
        candidate_text = "\n".join(candidate_lines) if candidate_lines else "(none)"

        system_prompt = (
            "You are a senior video editor and script doctor. "
            "Polish transcripts for professional delivery, removing filler noise, redundant takes, "
            "and obvious mistakes while preserving natural pacing and breathing." 
        )
        duration = transcript.duration
        keep_ratio = (1 - config.llm_cut_max_ratio) * 100
        min_duration = config.llm_cut_min_duration
        max_duration = config.llm_cut_max_duration
        extend_window = config.llm_cut_extend_sec
        single_word_rule = (
            "Cuts shorter than {min_duration:.2f}s are only allowed for isolated filler tokens."
            if config.llm_cut_allow_single_words
            else "Avoid proposing cuts shorter than {min_duration:.2f}s; rewrite them inside the clean script instead."
        ).format(min_duration=min_duration)

        if was_truncated:
            transcript_notice = f"Transcript (first {limit} chars shown):"
        else:
            transcript_notice = "Transcript:"

        user_prompt = (
            "Total runtime: {duration:.2f} seconds. Maintain at least {keep_ratio:.1f}% of the runtime.\n"
            "Tasks:\n"
            "1. Rewrite the transcript so it is grammatically clean and professional.\n"
            "2. Identify only the stretches that should be removed from the FINAL video (redundant lines, false starts, filler noise, long dead air).\n"
            "3. Preserve necessary breathing room and natural pacing.\n"
            "4. Produce concise reasons for any removal.\n"
            "{single_word_rule}\n"
            "- Every removal MUST overlap at least one candidate window listed below. You may extend a window by at most {extend_window:.2f}s on either side to land on natural pauses.\n"
            "- Do not recommend any single removal longer than {max_duration:.2f}s; break longer issues into multiple spans or rewrite them instead.\n\n"
            "Return ONLY strict JSON with keys: 'clean_script' (string), 'remove_segments' (array of objects with start/end/reason/confidence), optional 'notes'.\n"
            "Do not include conversational text outside JSON.\n\n"
            "Candidate removal windows (remove_segments must overlap these windows within ±{extend_window:.2f}s):\n{candidate_text}\n\n"
            "{transcript_notice}\n{transcript_text}"
        ).format(
            duration=duration,
            keep_ratio=keep_ratio,
            single_word_rule=single_word_rule,
            extend_window=extend_window,
            max_duration=max_duration,
            transcript_notice=transcript_notice,
            transcript_text=transcript_text,
            candidate_text=candidate_text,
        )

        raw = self._chat(user_prompt, system_prompt)
        payload = _parse_json_payload(raw)
        if not payload:
            LOGGER.warning("LLM returned no valid JSON for cut refinement; keeping heuristics")
            return LLMCutDecision(
                cuts=existing_cuts,
                clean_script=None,
                raw_prompt=user_prompt,
                raw_response=raw,
            )

        clean_script = str(payload.get("clean_script", "")).strip() or None
        segments = payload.get("remove_segments") or []
        preliminary: List[CutSpan] = []
        for entry in segments:
            try:
                start = float(entry["start"])
                end = float(entry["end"])
            except (KeyError, TypeError, ValueError):
                continue
            start = max(0.0, min(start, transcript.duration))
            end = max(0.0, min(end, transcript.duration))
            if end <= start:
                continue
            duration_span = end - start
            reason = str(entry.get("reason", "llm"))
            confidence = float(entry.get("confidence", 0.8))
            if (
                duration_span < config.llm_cut_min_duration
                and not config.llm_cut_allow_single_words
            ):
                continue
            preliminary.append(
                CutSpan(start=start, end=end, reason=reason, confidence=confidence)
            )

        allowed_windows = [
            (
                max(0.0, cut.start - config.llm_cut_extend_sec),
                min(transcript.duration, cut.end + config.llm_cut_extend_sec),
            )
            for cut in existing_cuts
        ]

        refined: List[CutSpan] = []
        for cut in sorted(preliminary, key=lambda c: c.start):
            overlaps: List[tuple[float, float]] = []
            for window_start, window_end in allowed_windows:
                overlap_start = max(cut.start, window_start)
                overlap_end = min(cut.end, window_end)
                if overlap_end - overlap_start > 0:
                    overlaps.append((overlap_start, overlap_end))
            if not overlaps:
                LOGGER.debug(
                    "Discarding cut outside candidate windows: %.2f-%.2f", cut.start, cut.end
                )
                continue
            for overlap_start, overlap_end in overlaps:
                span_len = overlap_end - overlap_start
                if span_len <= 0:
                    continue
                if span_len > config.llm_cut_max_duration:
                    cursor = overlap_start
                    while cursor < overlap_end - 1e-6:
                        next_end = min(overlap_end, cursor + config.llm_cut_max_duration)
                        segment_len = next_end - cursor
                        if segment_len >= min(config.llm_cut_min_duration, span_len):
                            refined.append(
                                CutSpan(
                                    start=cursor,
                                    end=next_end,
                                    reason=cut.reason,
                                    confidence=cut.confidence,
                                )
                            )
                        if next_end >= overlap_end:
                            break
                        cursor = next_end
                else:
                    if span_len < config.llm_cut_min_duration and span_len < 0.4:
                        continue
                    refined.append(
                        CutSpan(
                            start=overlap_start,
                            end=overlap_end,
                            reason=cut.reason,
                            confidence=cut.confidence,
                        )
                    )

        max_total = transcript.duration * config.llm_cut_max_ratio
        refined.sort(key=lambda cut: cut.start)
        total = sum(cut.duration for cut in refined)
        if total > max_total:
            LOGGER.warning(
                "LLM suggested cuts removing %.2fs (>%.1f%%); trimming list",
                total,
                config.llm_cut_max_ratio * 100,
            )
            trimmed: List[CutSpan] = []
            running = 0.0
            for cut in refined:
                if running + cut.duration > max_total:
                    break
                trimmed.append(cut)
                running += cut.duration
            refined = trimmed

        final_cuts = refined or existing_cuts
        return LLMCutDecision(
            cuts=final_cuts,
            clean_script=clean_script,
            raw_prompt=user_prompt,
            raw_response=raw,
        )


def build_llm_client(config: PipelineConfig) -> LLMClient:
    if config.llm_provider == "openai":
        if not config.openai_api_key:
            raise ValueError("OPENAI_API_KEY required for OpenAI provider")
        return OpenAILLMClient(api_key=config.openai_api_key, model=config.llm_model)
    return NullLLMClient()


__all__ = [
    "LLMCutDecision",
    "LLMClient",
    "LLMResponse",
    "NullLLMClient",
    "OpenAILLMClient",
    "build_llm_client",
]
