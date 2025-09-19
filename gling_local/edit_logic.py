from __future__ import annotations

import re
import string
from typing import Iterable, List

from .config import PipelineConfig
from .types import CutSpan, TranscriptBundle, TranscriptSegment, TranscriptWord


_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def _normalize(word: str) -> str:
    base = word.strip().lower()
    if not base:
        return ""
    base = base.translate(_PUNCT_TABLE)
    base = re.sub(r"\s+", "", base)
    while len(base) > 1 and len(set(base[-2:])) == 1 and base[-1] in {"m", "h", "a"}:
        base = base[:-1]
    return base


def _tokenize(text: str) -> List[str]:
    tokens = re.split(r"[^A-Za-z0-9']+", text.lower())
    return [token for token in tokens if token]


def detect_filler_cuts(transcript: TranscriptBundle, config: PipelineConfig) -> List[CutSpan]:
    fillers = {_normalize(word) for word in config.filler_words}
    padding = config.filler_padding_sec
    cuts: List[CutSpan] = []
    words: List[TranscriptWord] = list(transcript.iter_words())
    if not words:
        return cuts

    for idx, word in enumerate(words):
        normalized = _normalize(word.text)
        if normalized not in fillers:
            continue

        prev_end = words[idx - 1].end if idx > 0 else 0.0
        next_start = words[idx + 1].start if idx + 1 < len(words) else transcript.duration

        gap_before = max(0.0, word.start - prev_end)
        gap_after = max(0.0, next_start - word.end)
        pre_pad = min(padding, gap_before / 2.0) if gap_before else 0.0
        post_pad = min(padding, gap_after / 2.0) if gap_after else 0.0

        start = max(0.0, word.start - pre_pad)
        end = min(transcript.duration, word.end + post_pad)
        if end <= start:
            continue
        cuts.append(CutSpan(start=start, end=end, reason=f"filler:{normalized}"))
    return cuts


def detect_pause_cuts(transcript: TranscriptBundle, config: PipelineConfig) -> List[CutSpan]:
    if not config.remove_silence:
        return []

    threshold = config.min_pause_duration_sec
    merge_gap = config.max_pause_merge_gap_sec
    words: List[TranscriptWord] = list(transcript.iter_words())

    cuts: List[CutSpan] = []
    previous_end = 0.0

    for word in words:
        gap_start = max(0.0, previous_end)
        gap_end = max(0.0, word.start)
        gap_duration = gap_end - gap_start
        if gap_duration >= threshold:
            cuts.append(CutSpan(start=gap_start, end=gap_end, reason="silence"))
        previous_end = max(previous_end, word.end)

    trailing_gap = transcript.duration - previous_end
    if trailing_gap >= threshold:
        cuts.append(
            CutSpan(
                start=max(0.0, previous_end),
                end=transcript.duration,
                reason="silence",
            )
        )

    if not cuts:
        return cuts

    merged: List[CutSpan] = [CutSpan(cuts[0].start, cuts[0].end, cuts[0].reason, cuts[0].confidence)]
    for cut in cuts[1:]:
        current = merged[-1]
        if cut.start - current.end <= merge_gap:
            current.end = max(current.end, cut.end)
        else:
            merged.append(CutSpan(cut.start, cut.end, cut.reason, cut.confidence))

    return merged


def merge_cuts(*cut_groups: Iterable[CutSpan]) -> List[CutSpan]:
    cuts: List[CutSpan] = []
    for group in cut_groups:
        cuts.extend(group)
    cuts.sort(key=lambda cut: (cut.start, cut.end))

    merged: List[CutSpan] = []
    for cut in cuts:
        if not merged:
            merged.append(CutSpan(cut.start, cut.end, cut.reason, cut.confidence))
            continue
        current = merged[-1]
        if cut.start <= current.end + 1e-3:
            current.end = max(current.end, cut.end)
            current.confidence = max(current.confidence, cut.confidence)
            current.reason = ",".join(sorted(set(current.reason.split(",")) | {cut.reason}))
        else:
            merged.append(CutSpan(cut.start, cut.end, cut.reason, cut.confidence))
    return merged


def detect_protected_term_mispronunciations(
    transcript: TranscriptBundle, config: PipelineConfig
) -> List[CutSpan]:
    if not getattr(config, "protected_terms", None):
        return []

    padding = max(0.0, getattr(config, "protected_padding_sec", 0.2))
    cuts: List[CutSpan] = []
    seen: set[tuple[float, float]] = set()

    for segment in transcript.segments:
        for word in segment.words:
            normalized_word = _normalize(word.text)
            if not normalized_word:
                continue
            for term in config.protected_terms:
                canonical = _normalize(term.canonical)
                if not canonical:
                    continue
                max_start = term.max_start_sec
                if max_start is not None and word.start > max_start:
                    continue
                if normalized_word == canonical:
                    continue
                variant_norms = {_normalize(v) for v in term.variants}
                if normalized_word and normalized_word in variant_norms:
                    start = max(0.0, word.start - padding)
                    end = min(transcript.duration, word.end + padding)
                    key = (start, end)
                    if key in seen:
                        continue
                    cuts.append(
                        CutSpan(
                            start=start,
                            end=end,
                            reason=f"branding_mispronunciation:{canonical}",
                            confidence=0.9,
                        )
                    )
                    seen.add(key)
                    break
    return cuts


def detect_redundant_take_candidates(
    transcript: TranscriptBundle, config: PipelineConfig
) -> List[CutSpan]:
    similarity_threshold = max(0.0, min(1.0, config.semantic_redundancy_similarity))
    candidates: List[CutSpan] = []
    previous_segments: List[TranscriptSegment] = []

    for segment in transcript.segments:
        text = segment.text.strip()
        if not text:
            continue
        tokens = _tokenize(text)
        if not tokens:
            continue
        unique_tokens = set(tokens)
        best_similarity = 0.0
        for recent in reversed(previous_segments[-3:]):
            recent_tokens = _tokenize(recent.text)
            if not recent_tokens:
                continue
            recent_unique = set(recent_tokens)
            intersection = len(unique_tokens & recent_unique)
            if not intersection:
                continue
            similarity = intersection / max(len(unique_tokens), len(recent_unique))
            if similarity > best_similarity:
                best_similarity = similarity
        if best_similarity >= similarity_threshold:
            candidates.append(
                CutSpan(
                    start=segment.start,
                    end=segment.end,
                    reason="redundant_take",
                    confidence=best_similarity,
                )
            )
        previous_segments.append(segment)
    return candidates


def detect_rambling_candidates(
    transcript: TranscriptBundle, config: PipelineConfig
) -> List[CutSpan]:
    min_duration = max(0.0, config.rambling_min_duration)
    unique_ratio = max(0.0, min(1.0, config.rambling_unique_token_ratio))
    candidates: List[CutSpan] = []

    for segment in transcript.segments:
        duration = max(0.0, segment.end - segment.start)
        if duration < min_duration:
            continue
        tokens = _tokenize(segment.text)
        if len(tokens) < 6:
            continue
        unique_tokens = set(tokens)
        ratio = len(unique_tokens) / len(tokens)
        if ratio <= unique_ratio:
            candidates.append(
                CutSpan(
                    start=segment.start,
                    end=segment.end,
                    reason="rambling_low_density",
                    confidence=1.0 - ratio,
                )
            )
    return candidates


def remove_spans_from_transcript(
    transcript: TranscriptBundle, spans: Iterable[CutSpan]
) -> TranscriptBundle:
    span_list = list(spans)
    if not span_list:
        return transcript

    def _overlaps(word: TranscriptWord) -> bool:
        for span in span_list:
            if word.end <= span.start or word.start >= span.end:
                continue
            return True
        return False

    new_segments: List[TranscriptSegment] = []
    for segment in transcript.segments:
        filtered_words: List[TranscriptWord] = []
        for word in segment.words:
            if _overlaps(word):
                continue
            filtered_words.append(
                TranscriptWord(
                    start=word.start,
                    end=word.end,
                    text=word.text,
                    confidence=word.confidence,
                )
            )
        if filtered_words:
            text = " ".join(word.text for word in filtered_words)
        else:
            text = ""
        new_segments.append(
            TranscriptSegment(
                start=segment.start,
                end=segment.end,
                text=text,
                words=filtered_words,
                speaker=segment.speaker,
            )
        )

    return TranscriptBundle(
        duration=transcript.duration,
        language=transcript.language,
        segments=new_segments,
    )


__all__ = [
    "detect_filler_cuts",
    "detect_pause_cuts",
    "merge_cuts",
    "detect_redundant_take_candidates",
    "detect_rambling_candidates",
    "remove_spans_from_transcript",
]
