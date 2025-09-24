from __future__ import annotations

from gling_local.pipeline import _snap_llm_cuts, _coalesce_llm_cuts, _apply_llm_content_guards
from gling_local.types import CutSpan, TranscriptBundle, TranscriptSegment, TranscriptWord


def _bundle(words: list[TranscriptWord], duration: float = 10.0) -> TranscriptBundle:
    segment = TranscriptSegment(start=0.0, end=duration, text=" ".join(w.text for w in words), words=words)
    return TranscriptBundle(duration=duration, language="en", segments=[segment])


def test_snap_llm_cuts_aligns_to_nearest_boundaries():
    words = [
        TranscriptWord(start=0.0, end=1.0, text="intro"),
        TranscriptWord(start=1.2, end=2.0, text="repeat"),
        TranscriptWord(start=2.5, end=3.2, text="resolution"),
    ]
    transcript = _bundle(words)
    heuristics = [CutSpan(start=4.0, end=4.6, reason="silence")]
    llm_cut = CutSpan(start=1.15, end=2.05, reason="redundant_take")

    snapped = _snap_llm_cuts(
        [llm_cut],
        transcript,
        heuristics,
        slack=0.4,
        pause_threshold=0.18,
    )

    assert len(snapped) == 1
    aligned = snapped[0]
    assert aligned.start == words[1].start  # snaps to the nearest forward boundary (1.2)
    assert aligned.end == words[1].end  # snaps up to 2.0 boundary
    assert aligned.reason == llm_cut.reason


def test_snap_llm_cuts_keeps_original_when_no_boundary_within_slack():
    words = [
        TranscriptWord(start=0.0, end=1.0, text="intro"),
        TranscriptWord(start=5.0, end=6.0, text="outro"),
    ]
    transcript = _bundle(words, duration=8.0)
    heuristics: list[CutSpan] = []
    llm_cut = CutSpan(start=2.0, end=2.5, reason="rambling")

    snapped = _snap_llm_cuts(
        [llm_cut],
        transcript,
        heuristics,
        slack=0.2,
        pause_threshold=0.18,
    )

    assert len(snapped) == 1
    aligned = snapped[0]
    assert aligned.start == llm_cut.start
    assert aligned.end == llm_cut.end
    assert aligned.reason == llm_cut.reason


def test_snap_llm_cuts_bypasses_snapping_when_negative_slack():
    words = [TranscriptWord(start=0.0, end=1.0, text="intro")]
    transcript = _bundle(words, duration=5.0)
    heuristics: list[CutSpan] = []
    llm_cut = CutSpan(start=1.7, end=2.6, reason="experiment")

    snapped = _snap_llm_cuts(
        [llm_cut],
        transcript,
        heuristics,
        slack=-1.0,
        pause_threshold=0.18,
    )

    assert len(snapped) == 1
    aligned = snapped[0]
    assert aligned.start == llm_cut.start
    assert aligned.end == llm_cut.end


def test_coalesce_llm_cuts_merges_overlap_and_preserves_reason_confidence():
    cuts = [
        CutSpan(start=10.0, end=12.0, reason="redundant", confidence=0.7),
        CutSpan(start=11.5, end=13.0, reason="filler", confidence=0.9),
        CutSpan(start=14.0, end=15.0, reason="aside", confidence=0.8),
    ]

    merged = _coalesce_llm_cuts(cuts)

    assert len(merged) == 2
    first, second = merged
    assert first.start == 10.0
    assert first.end == 13.0
    assert set(first.reason.split(",")) == {"filler", "redundant"}
    assert first.confidence == 0.9
    assert second.start == 14.0
    assert second.end == 15.0
    assert second.reason == "aside"


def test_apply_llm_content_guards_blocks_mid_sentence_cut():
    words = [
        TranscriptWord(start=0.0, end=1.0, text="But"),
        TranscriptWord(start=1.0, end=2.0, text="actually"),
        TranscriptWord(start=2.0, end=3.0, text="replaces"),
        TranscriptWord(start=3.0, end=3.8, text="vpn"),
        TranscriptWord(start=3.8, end=4.6, text="cost"),
        TranscriptWord(start=4.6, end=5.6, text="Now"),
    ]
    segments = [
        TranscriptSegment(start=0.0, end=2.0, text="But actually", words=words[:2]),
        TranscriptSegment(start=2.0, end=4.6, text="replaces vpn cost", words=words[2:5]),
        TranscriptSegment(start=4.6, end=6.0, text="Now it's great.", words=[words[5]]),
    ]
    transcript = TranscriptBundle(duration=6.0, language="en", segments=segments)
    cut = CutSpan(start=2.0, end=4.6, reason="redundancy", confidence=0.98)

    guarded = _apply_llm_content_guards([cut], transcript)

    assert guarded == []


def test_apply_llm_content_guards_preserves_unique_token_segment():
    words = [
        TranscriptWord(start=0.0, end=1.0, text="Intro."),
        TranscriptWord(start=1.2, end=2.2, text="useless"),
        TranscriptWord(start=2.2, end=3.0, text="vpns"),
        TranscriptWord(start=3.2, end=4.2, text="Summary."),
    ]
    segments = [
        TranscriptSegment(start=0.0, end=1.0, text="Intro.", words=[words[0]]),
        TranscriptSegment(start=1.2, end=3.0, text="useless vpns", words=words[1:3]),
        TranscriptSegment(start=3.2, end=4.2, text="Summary.", words=[words[3]]),
    ]
    transcript = TranscriptBundle(duration=4.5, language="en", segments=segments)
    cut = CutSpan(start=1.2, end=3.0, reason="redundancy", confidence=0.98)

    guarded = _apply_llm_content_guards([cut], transcript)

    assert guarded == []
