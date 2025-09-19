from __future__ import annotations

from gling_local import edit_logic
from gling_local.config import PipelineConfig
from gling_local.types import TranscriptBundle, TranscriptSegment


def _bundle_from_segments(*segments: TranscriptSegment) -> TranscriptBundle:
    duration = max((seg.end for seg in segments), default=0.0)
    return TranscriptBundle(duration=duration, language="en", segments=list(segments))


def test_detect_redundant_take_candidates_flags_high_similarity():
    config = PipelineConfig(semantic_redundancy_similarity=0.6)
    segments = [
        TranscriptSegment(start=0.0, end=5.0, text="We shipped the new proxy update", words=[]),
        TranscriptSegment(start=5.0, end=10.0, text="We shipped the new proxy update", words=[]),
        TranscriptSegment(start=10.0, end=15.0, text="Unique follow-up details", words=[]),
    ]
    bundle = _bundle_from_segments(*segments)

    candidates = edit_logic.detect_redundant_take_candidates(bundle, config)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.reason == "redundant_take"
    assert candidate.start == segments[1].start
    assert candidate.end == segments[1].end


def test_detect_rambling_candidates_flags_low_density():
    config = PipelineConfig(rambling_min_duration=5.0, rambling_unique_token_ratio=0.75)
    dense_segment = TranscriptSegment(
        start=0.0,
        end=4.0,
        text="Short focused update on the proxy roadmap",
        words=[],
    )
    rambling_segment = TranscriptSegment(
        start=4.0,
        end=20.0,
        text="""
        basically we kind of sort of go over the same thing again and again because you know
        we really just like want to right now talk about how we maybe maybe just like actually
        keep repeating the same proxy update notes over and over again without adding anything new
        """.strip(),
        words=[],
    )
    bundle = _bundle_from_segments(dense_segment, rambling_segment)

    candidates = edit_logic.detect_rambling_candidates(bundle, config)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.reason == "rambling_low_density"
    assert candidate.start == rambling_segment.start
    assert candidate.end == rambling_segment.end
