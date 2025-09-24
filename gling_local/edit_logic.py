from __future__ import annotations

import array
import logging
import re
import string
import wave
from bisect import bisect_left
from pathlib import Path
from typing import Iterable, List, Optional, Set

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

    neighbor_fillers = fillers | {"so"}

    for idx, word in enumerate(words):
        normalized = _normalize(word.text)
        if normalized not in fillers:
            continue

        prev_word = words[idx - 1] if idx > 0 else None
        next_word = words[idx + 1] if idx + 1 < len(words) else None
        prev_norm = _normalize(prev_word.text) if prev_word else ""
        next_norm = _normalize(next_word.text) if next_word else ""

        if normalized == "so":
            next_gap = max(0.0, next_word.start - word.end) if next_word else 0.0
            if next_norm in fillers and next_norm != "so" and next_gap <= max(padding * 2.0, 0.4):
                # Defer to the following filler span, which will absorb this "so".
                continue
            if next_norm not in neighbor_fillers and prev_norm not in neighbor_fillers and next_norm:
                continue

        prev_end = prev_word.end if prev_word else 0.0
        next_start = next_word.start if next_word else transcript.duration

        gap_before = max(0.0, word.start - prev_end)
        gap_after = max(0.0, next_start - word.end)
        pre_pad = min(padding, gap_before / 2.0) if gap_before else 0.0
        post_pad = min(padding, gap_after / 2.0) if gap_after else 0.0

        start = max(0.0, word.start - pre_pad)
        end = min(transcript.duration, word.end + post_pad)

        reason_tokens: Set[str] = {f"filler:{normalized}"}

        if normalized != "so" and prev_word and _normalize(prev_word.text) == "so":
            gap = max(0.0, word.start - prev_word.end)
            max_gap = max(padding * 2.0, 0.3)
            if gap <= max_gap:
                so_prev = words[idx - 2] if idx - 1 > 0 else None
                so_prev_end = so_prev.end if so_prev else 0.0
                so_gap_before = max(0.0, prev_word.start - so_prev_end)
                so_pre_pad = min(padding, so_gap_before / 2.0) if so_gap_before else padding
                start = min(start, max(0.0, prev_word.start - so_pre_pad))
                reason_tokens.add("filler:so")

        if end <= start:
            continue
        cuts.append(CutSpan(start=start, end=end, reason=",".join(sorted(reason_tokens))))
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


def build_utterance_windows(
    transcript: TranscriptBundle,
    min_duration: float,
) -> List[CutSpan]:
    if not transcript.segments:
        return []
    if not any(segment.utterance_id for segment in transcript.segments):
        return []

    threshold = max(0.0, min_duration)
    windows: List[CutSpan] = []
    seen: Set[tuple[float, float]] = set()

    for segment in transcript.segments:
        duration = max(0.0, segment.end - segment.start)
        if duration < threshold:
            continue
        key = (round(segment.start, 3), round(segment.end, 3))
        if key in seen:
            continue
        windows.append(
            CutSpan(
                start=segment.start,
                end=segment.end,
                reason="utterance",
                confidence=0.85,
            )
        )
        seen.add(key)

    return windows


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
                utterance_id=segment.utterance_id,
            )
        )

    return TranscriptBundle(
        duration=transcript.duration,
        language=transcript.language,
        segments=new_segments,
    )


def load_pcm_audio(audio_path: Path) -> tuple[int, array.array]:
    with wave.open(str(audio_path), "rb") as handle:
        nchannels = handle.getnchannels()
        sampwidth = handle.getsampwidth()
        framerate = handle.getframerate()
        nframes = handle.getnframes()
        frames = handle.readframes(nframes)
    if nchannels != 1 or sampwidth != 2:
        raise ValueError("Expected mono 16-bit PCM audio for filler refinement")
    samples = array.array("h")
    samples.frombytes(frames)
    return framerate, samples


def _decibel_to_amplitude(db: float) -> float:
    return 10.0 ** (db / 20.0)


def _expand_start_index(
    samples: array.array,
    start_idx: int,
    limit_idx: int,
    threshold: int,
    max_extra: int,
    silence_samples: int,
) -> int:
    search_idx = max(limit_idx, start_idx - max_extra)
    loud_idx = start_idx
    silence_run = 0
    seen_loud = False
    for idx in range(start_idx - 1, search_idx - 1, -1):
        amplitude = abs(samples[idx])
        if amplitude > threshold:
            loud_idx = idx
            silence_run = 0
            seen_loud = True
        else:
            if seen_loud:
                silence_run += 1
                if silence_run >= silence_samples:
                    return max(search_idx, loud_idx)
    return max(search_idx, loud_idx if seen_loud else start_idx)


def _expand_end_index(
    samples: array.array,
    end_idx: int,
    limit_idx: int,
    threshold: int,
    max_extra: int,
    silence_samples: int,
) -> int:
    search_limit = min(limit_idx, end_idx + max_extra)
    loud_idx = end_idx
    silence_run = 0
    seen_loud = False
    idx = end_idx
    while idx < search_limit:
        amplitude = abs(samples[idx])
        if amplitude > threshold:
            loud_idx = idx
            silence_run = 0
            seen_loud = True
        else:
            if seen_loud:
                silence_run += 1
                if silence_run >= silence_samples:
                    return min(search_limit, loud_idx + 1)
        idx += 1
    return min(search_limit, loud_idx + 1 if seen_loud else end_idx)


def refine_filler_cuts_with_audio(
    transcript: TranscriptBundle,
    audio_path: Path,
    cuts: Iterable[CutSpan],
    config: PipelineConfig,
    *,
    audio_cache: Optional[tuple[int, array.array]] = None,
    logger: Optional[logging.Logger] = None,
) -> List[CutSpan]:
    span_list = list(cuts)
    if not span_list or not config.filler_waveform_expand:
        return span_list

    try:
        if audio_cache is None:
            sample_rate, samples = load_pcm_audio(audio_path)
        else:
            sample_rate, samples = audio_cache
    except Exception as exc:  # pragma: no cover - defensive logging only
        if logger:
            logger.warning("Filler waveform refinement skipped: %s", exc)
        return span_list

    amplitude_threshold = int(
        max(1.0, 32767.0 * _decibel_to_amplitude(config.filler_waveform_threshold_db))
    )
    silence_samples = max(1, int(config.filler_waveform_min_silence_sec * sample_rate))
    max_extra_samples = max(0, int(config.filler_waveform_max_extra_sec * sample_rate))
    window_samples = max(1, int(config.filler_waveform_window_sec * sample_rate))
    search_extra = min(max_extra_samples, window_samples)

    words: List[TranscriptWord] = [
        word
        for segment in transcript.segments
        for word in segment.words
    ]
    words.sort(key=lambda word: word.start)
    word_starts = [word.start for word in words]
    word_ends = [word.end for word in words]

    total_samples = len(samples)
    refined: List[CutSpan] = []

    for cut in span_list:
        start_idx = max(0, min(total_samples - 1, int(round(cut.start * sample_rate))))
        end_idx = max(0, min(total_samples, int(round(cut.end * sample_rate))))

        prev_end_time = 0.0
        if word_ends:
            prev_idx = bisect_left(word_ends, cut.start) - 1
            if prev_idx >= 0:
                prev_end_time = word_ends[prev_idx]

        next_start_time = transcript.duration
        if word_starts:
            next_idx = bisect_left(word_starts, cut.end)
            if next_idx < len(word_starts):
                next_start_time = word_starts[next_idx]

        start_limit_time = max(0.0, prev_end_time - config.filler_waveform_max_extra_sec)
        end_limit_time = min(
            transcript.duration,
            next_start_time + config.filler_waveform_max_extra_sec,
        )

        start_limit_idx = max(0, int(round(start_limit_time * sample_rate)))
        end_limit_idx = min(total_samples, int(round(end_limit_time * sample_rate)))

        expanded_start_idx = _expand_start_index(
            samples,
            start_idx,
            start_limit_idx,
            amplitude_threshold,
            search_extra,
            silence_samples,
        )
        expanded_end_idx = _expand_end_index(
            samples,
            end_idx,
            end_limit_idx,
            amplitude_threshold,
            search_extra,
            silence_samples,
        )

        if expanded_end_idx <= expanded_start_idx:
            refined.append(cut)
            continue

        if logger:
            logger.debug(
                "Refined filler cut %.3f-%.3f → %.3f-%.3f",
                cut.start,
                cut.end,
                expanded_start_idx / sample_rate,
                expanded_end_idx / sample_rate,
            )

        refined.append(
            CutSpan(
                start=expanded_start_idx / sample_rate,
                end=expanded_end_idx / sample_rate,
                reason=cut.reason,
                confidence=cut.confidence,
            )
        )

    return refined


def _find_quiet_window(
    samples: array.array,
    start_idx: int,
    end_idx: int,
    threshold: int,
    min_run: int,
) -> Optional[tuple[int, int]]:
    if end_idx <= start_idx:
        return None
    segment = samples[start_idx:end_idx]
    length = len(segment)
    if length <= 0:
        return None
    quiet = [abs(sample) <= threshold for sample in segment]

    lead_start = None
    count = 0
    run_start = 0
    for idx, is_quiet in enumerate(quiet):
        if is_quiet:
            if count == 0:
                run_start = idx
            count += 1
            if count >= min_run:
                lead_start = run_start
                break
        else:
            count = 0
    if lead_start is None:
        return None

    trail_end = None
    count = 0
    run_end = length
    for idx in range(length - 1, -1, -1):
        if quiet[idx]:
            if count == 0:
                run_end = idx + 1
            count += 1
            if count >= min_run:
                trail_end = run_end
                break
        else:
            count = 0
    if trail_end is None or trail_end <= lead_start:
        return None

    return start_idx + lead_start, start_idx + trail_end


def refine_pause_cuts_with_audio(
    audio_path: Path,
    cuts: Iterable[CutSpan],
    config: PipelineConfig,
    *,
    audio_cache: Optional[tuple[int, array.array]] = None,
    logger: Optional[logging.Logger] = None,
) -> List[CutSpan]:
    span_list = list(cuts)
    if not span_list or not config.pause_waveform_validate:
        return span_list

    try:
        if audio_cache is None:
            sample_rate, samples = load_pcm_audio(audio_path)
        else:
            sample_rate, samples = audio_cache
    except Exception as exc:  # pragma: no cover - defensive logging only
        if logger:
            logger.warning("Pause waveform validation skipped: %s", exc)
        return span_list

    amplitude_threshold = int(
        max(1.0, 32767.0 * _decibel_to_amplitude(config.pause_waveform_threshold_db))
    )
    min_run = max(1, int(config.pause_waveform_min_silence_sec * sample_rate))
    total_samples = len(samples)
    quiet_ratio_cutoff = max(0.0, min(1.0, config.pause_waveform_quiet_ratio))

    refined: List[CutSpan] = []
    for cut in span_list:
        start_idx = max(0, min(total_samples - 1, int(round(cut.start * sample_rate))))
        end_idx = max(0, min(total_samples, int(round(cut.end * sample_rate))))
        if end_idx <= start_idx:
            refined.append(cut)
            continue

        window = samples[start_idx:end_idx]
        if not window:
            refined.append(cut)
            continue

        quiet_samples = sum(1 for sample in window if abs(sample) <= amplitude_threshold)
        quiet_ratio = quiet_samples / len(window)
        if quiet_ratio < quiet_ratio_cutoff:
            if logger:
                logger.debug(
                    "Dropping pause cut %.3f-%.3f (quiet_ratio=%.2f)",
                    cut.start,
                    cut.end,
                    quiet_ratio,
                )
            continue

        quiet_window = _find_quiet_window(
            samples,
            start_idx,
            end_idx,
            amplitude_threshold,
            min_run,
        )
        if not quiet_window:
            if logger:
                logger.debug(
                    "Dropping pause cut %.3f-%.3f (no contiguous quiet run)",
                    cut.start,
                    cut.end,
                )
            continue

        new_start_idx, new_end_idx = quiet_window
        new_start = new_start_idx / sample_rate
        new_end = new_end_idx / sample_rate

        if new_end - new_start <= 0:
            continue

        if logger and (abs(new_start - cut.start) > 0.02 or abs(new_end - cut.end) > 0.02):
            logger.debug(
                "Refined pause cut %.3f-%.3f → %.3f-%.3f",
                cut.start,
                cut.end,
                new_start,
                new_end,
            )

        refined.append(
            CutSpan(
                start=new_start,
                end=new_end,
                reason=cut.reason,
                confidence=cut.confidence,
            )
        )

    return refined


__all__ = [
    "detect_filler_cuts",
    "detect_pause_cuts",
    "merge_cuts",
    "detect_redundant_take_candidates",
    "build_utterance_windows",
    "detect_rambling_candidates",
    "remove_spans_from_transcript",
    "refine_filler_cuts_with_audio",
    "refine_pause_cuts_with_audio",
    "filter_short_keep_cuts",
]


def filter_short_keep_cuts(
    cuts: List[CutSpan],
    total_duration: float,
    min_keep: float,
    logger: Optional[logging.Logger] = None,
) -> List[CutSpan]:
    if min_keep <= 0 or not cuts:
        return cuts

    def _has_filler_reason(span: CutSpan) -> bool:
        return any(token.strip().startswith("filler") for token in span.reason.split(","))

    sorted_cuts = merge_cuts(cuts)
    to_remove: Set[int] = set()

    epsilon = 1e-6
    prev_end = 0.0
    for idx, cut in enumerate(sorted_cuts):
        keep_len = max(0.0, cut.start - prev_end)
        if keep_len > epsilon and keep_len + epsilon < min_keep:
            target = idx - 1 if idx > 0 else idx
            prev_cut = sorted_cuts[idx - 1] if idx > 0 else None
            prev_has_filler = _has_filler_reason(prev_cut) if prev_cut else False
            current_has_filler = _has_filler_reason(cut)

            if prev_cut and prev_has_filler and current_has_filler:
                # Merge adjacent filler spans so both stay removed without
                # reintroducing the short keep.
                prev_cut.end = max(prev_cut.end, cut.end)
                prev_cut.confidence = max(prev_cut.confidence, cut.confidence)
                prev_reasons = set(token.strip() for token in prev_cut.reason.split(",") if token)
                curr_reasons = set(token.strip() for token in cut.reason.split(",") if token)
                prev_cut.reason = ",".join(sorted(prev_reasons | curr_reasons))
                to_remove.add(idx)
                if logger:
                    logger.debug(
                        "Merged filler cuts %d and %d (%.3f-%.3f)+(%.3f-%.3f) to eliminate %.3fs keep",
                        idx - 1,
                        idx,
                        prev_cut.start,
                        prev_cut.end,
                        cut.start,
                        cut.end,
                        keep_len,
                    )
                prev_end = prev_cut.end
                continue

            if prev_cut:
                if prev_has_filler and not current_has_filler:
                    target = idx
                elif current_has_filler and not prev_has_filler:
                    target = idx - 1

            to_remove.add(target)
            if logger:
                span = sorted_cuts[target]
                logger.debug(
                    "Dropping cut %d (%.3f-%.3f) to eliminate %.3fs keep",
                    target,
                    span.start,
                    span.end,
                    keep_len,
                )
        prev_end = cut.end

    tail_keep = max(0.0, total_duration - prev_end)
    if tail_keep > epsilon and tail_keep + epsilon < min_keep and sorted_cuts:
        candidate_idx = len(sorted_cuts) - 1
        while candidate_idx > 0 and _has_filler_reason(sorted_cuts[candidate_idx]):
            candidate_idx -= 1
        to_remove.add(candidate_idx)
        if logger:
            span = sorted_cuts[candidate_idx]
            logger.debug(
                "Dropping trailing cut (%.3f-%.3f) to eliminate %.3fs keep",
                span.start,
                span.end,
                tail_keep,
            )

    if not to_remove:
        return sorted_cuts

    filtered = [cut for idx, cut in enumerate(sorted_cuts) if idx not in to_remove]
    return merge_cuts(filtered)
