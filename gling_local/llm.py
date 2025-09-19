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
        candidate_cuts: List[CutSpan],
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
        candidate_cuts: List[CutSpan],
        config: PipelineConfig,
    ) -> LLMCutDecision:
        return LLMCutDecision(cuts=[], clean_script=None)


class OpenAILLMClient(LLMClient):
    def __init__(self, config: PipelineConfig) -> None:
        from openai import OpenAI

        if not config.openai_api_key:
            raise ValueError("OPENAI_API_KEY required for OpenAI provider")
        self.client = OpenAI(api_key=config.openai_api_key)
        self.config = config
        self.model = config.llm_model or "gpt-5"

    def _chat(self, prompt: str, system: str) -> str:
        reasoning = None
        if self.config.llm_reasoning_effort:
            reasoning = {"effort": self.config.llm_reasoning_effort}
        text_settings = None
        if self.config.llm_verbosity:
            text_settings = {"verbosity": self.config.llm_verbosity}

        request_kwargs: dict[str, object] = {
            "model": self.model,
            "input": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        if reasoning:
            request_kwargs["reasoning"] = reasoning
        if text_settings:
            request_kwargs["text"] = text_settings

        response = self.client.responses.create(**request_kwargs)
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
        candidate_cuts: List[CutSpan],
        config: PipelineConfig,
    ) -> LLMCutDecision:
        transcript_lines: List[str] = []
        for segment in transcript.segments:
            text = segment.text.strip()
            if not text:
                continue
            transcript_lines.append(f"[{segment.start:.2f}-{segment.end:.2f}] {text}")

        transcript_text = "\n".join(transcript_lines)
        raw_limit = config.llm_transcript_max_chars
        limit = None
        if raw_limit is not None and raw_limit > 0:
            limit = max(1000, raw_limit)
        was_truncated = False
        if limit is not None and len(transcript_text) > limit:
            transcript_text = transcript_text[:limit]
            transcript_text += "\n...[TRUNCATED]"
            was_truncated = True

        candidate_lines: List[str] = []
        candidate_text = ""
        if candidate_cuts:
            for idx, cut in enumerate(candidate_cuts, start=1):
                candidate_lines.append(
                    f"{idx}. {{\"start\": {cut.start:.2f}, \"end\": {cut.end:.2f}, \"reason\": \"{cut.reason}\"}}"
                )
            candidate_text = "\n".join(candidate_lines)

        system_prompt = (
            "You are a senior video editor and script doctor responsible for the final timeline of a produced video. "
            "Treat this transcript as the voice track that must stay aligned with the footage and overall story arc. "
            "Polish transcripts for professional delivery, removing filler noise, redundant takes, "
            "and obvious mistakes while preserving natural pacing and breathing. "
            "You always confirm the speaker finishes a thought before trimming, and you prefer "
            "rewriting important but messy phrasing over deleting it. "
            "You actively collapse redundant phrases, stacked qualifiers, and repeated disclaimers so the script stays tight without losing meaning. "
            "When a line sounds uncertain, self-contradictory, or error-prone, you rewrite it confidently and accurately; remove it only if it adds no value. "
            "You may restructure sentences or merge ideas to restore a fluent, authoritative delivery while preserving the speaker's intent. "
            "Whenever two adjacent sentences or short stretches repeat the same insight, collapse them into a single polished delivery or keep only the stronger version. "
            "If you are unsure whether a stretch is essential, keep it and rewrite—never delete unique insights, instructions, or key narrative beats. "
            "Aim for purposeful, high-level edits: rewrite to elevate clarity, and only cut when that improves the viewing experience without hollowing out the narrative. "
            "All cut boundaries must land on audible pauses, sentence breaks, or silence—never "
            "in the middle of words or while an idea is still unfolding."
        )
        if config.llm_additional_prompt:
            system_prompt = f"{system_prompt} {config.llm_additional_prompt.strip()}"
        duration = transcript.duration
        keep_ratio = (1 - config.llm_cut_max_ratio) * 100
        min_duration = config.llm_cut_min_duration
        max_duration = config.llm_cut_max_duration
        single_word_rule = (
            "Cuts shorter than {min_duration:.2f}s are only allowed for isolated filler tokens."
            if config.llm_cut_allow_single_words
            else "Avoid proposing cuts shorter than {min_duration:.2f}s; rewrite them inside the clean script instead."
        ).format(min_duration=min_duration)

        if candidate_cuts:
            window_guidance = (
                "- Prefer aligning removals with the safe anchor windows below; they already land on silence or filler noise.\n"
                "- You may propose additional removals outside these anchors when they materially improve the story, but keep start and end on natural pauses or breaths.\n"
            )
            candidate_section = (
                "Safe anchor windows (already on quiet / hesitation moments):\n"
                "{candidate_text}\n\n"
            ).format(candidate_text=candidate_text)
        else:
            window_guidance = (
                "- Choose removal windows freely across the timeline, but always land on actual pauses, breaths, or silence—never mid-word or mid-sentence.\n"
                "- If you are unsure about a stretch, rewrite it confidently in the clean script instead of trimming it away.\n"
            )
            candidate_section = ""

        if was_truncated:
            transcript_notice = f"Transcript (first {limit} chars shown):"
        else:
            transcript_notice = "Transcript:"

        user_prompt = (
            "Total runtime: {duration:.2f} seconds. Maintain at least {keep_ratio:.1f}% of the runtime.\n"
            "Tasks:\n"
            "1. Rewrite the transcript so it is grammatically clean and professional.\n"
            "2. Identify only the stretches that should be removed from the FINAL video (redundant lines, false starts, filler noise, long dead air).\n"
            "   - If a passage contains unique information, keep it and rewrite it cleanly instead of deleting it.\n"
            "   - If you remove one instance of a repeated idea, keep the strongest delivery of that idea.\n"
            "   - Merge repetitive phrasing inside a kept sentence (e.g., stacked \"like\", \"basically\", \"you know\") so the line is concise.\n"
            "   - Replace hesitant or unsure language (\"I guess\", \"maybe\", self-corrections) with a confident, accurate rewrite inside the clean script unless the content should be removed entirely.\n"
            "   - Remove only when the segment is filler/hesitation, an abandoned false start, a factual mistake you cannot safely correct, or a truly redundant retake.\n"
            "   - Pure filler noises (um/uh/ah) are already stripped heuristically; only recommend removal if they sit inside a larger problem span.\n"
            "   - If your removal list would push total deletions past the allowed ratio, rework the prose instead of cutting further.\n"
            "   - When a moment benefits from context or connective tissue, rewrite it rather than erasing it.\n"
            "3. Preserve necessary breathing room and natural pacing; extend or shrink recommendations to land on natural pauses so you never cut mid-word or mid-sentence.\n"
            "4. When the speaker fully repeats an explanation, drop the weaker repetition and smooth the transition in the clean script so the story still flows.\n"
            "5. Flag factual slips or verbal mistakes in 'notes' if you cannot safely fix them, and prefer rewriting over silence wherever possible.\n"
            "6. Produce concise reasons for any removal, reference the removal category (filler, redundancy, false-start, mistake), and include a confidence score between 0.0 and 1.0 only when you are genuinely certain.\n"
            "7. Before finalizing the clean script, scan for back-to-back sentences or short paragraphs that repeat the same idea and merge or remove the weaker repetition so each insight appears once.\n"
            "{single_word_rule}\n"
            "- Any removal you suggest will be snapped to the nearest safe pause within ±{snap_window:.2f}s; if no safe boundary is found we will drop the suggestion.\n"
            "{window_guidance}"
            "- Do not recommend any single removal longer than {max_duration:.2f}s; break longer issues into multiple spans or rewrite them instead.\n\n"
            "Return ONLY strict JSON with keys: 'clean_script' (string), 'remove_segments' (array of objects with start/end/reason/confidence), optional 'notes'.\n"
            "Do not include conversational text outside JSON.\n\n"
            "{transcript_notice}\n{transcript_text}"
        ).format(
            duration=duration,
            keep_ratio=keep_ratio,
            single_word_rule=single_word_rule,
            snap_window=config.llm_window_slack_sec,
            window_guidance=window_guidance,
            max_duration=max_duration,
            transcript_notice=transcript_notice,
            transcript_text=transcript_text,
        )

        if candidate_section:
            user_prompt = user_prompt.replace(
                f"{transcript_notice}\n{transcript_text}",
                f"{candidate_section}{transcript_notice}\n{transcript_text}",
            )

        raw = self._chat(user_prompt, system_prompt)
        payload = _parse_json_payload(raw)
        if not payload:
            LOGGER.warning("LLM returned no valid JSON for cut refinement; keeping heuristics")
            return LLMCutDecision(
                cuts=[],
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
                max(0.0, cut.start - config.llm_cut_extend_sec - config.llm_window_slack_sec),
                min(transcript.duration, cut.end + config.llm_cut_extend_sec + config.llm_window_slack_sec),
            )
            for cut in candidate_cuts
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
                allow_free = config.llm_allow_unbounded_cuts or not allowed_windows
                if not allow_free:
                    LOGGER.debug(
                        "Discarding cut outside candidate windows: %.2f-%.2f",
                        cut.start,
                        cut.end,
                    )
                    continue
                overlaps = [(
                    max(0.0, cut.start - config.llm_window_slack_sec),
                    min(transcript.duration, cut.end + config.llm_window_slack_sec),
                )]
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

        final_cuts = refined if refined else []
        return LLMCutDecision(
            cuts=final_cuts,
            clean_script=clean_script,
            raw_prompt=user_prompt,
            raw_response=raw,
        )


def build_llm_client(config: PipelineConfig) -> LLMClient:
    if config.llm_provider == "openai":
        return OpenAILLMClient(config)
    return NullLLMClient()


__all__ = [
    "LLMCutDecision",
    "LLMClient",
    "LLMResponse",
    "NullLLMClient",
    "OpenAILLMClient",
    "build_llm_client",
]
