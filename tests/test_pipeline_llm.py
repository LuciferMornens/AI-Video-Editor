from __future__ import annotations

from gling_local.pipeline import _snap_llm_cuts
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

    snapped = _snap_llm_cuts([llm_cut], transcript, heuristics, slack=0.4)

    assert len(snapped) == 1
    aligned = snapped[0]
    assert aligned.start == words[0].end  # snaps down to 1.0 boundary
    assert aligned.end == words[1].end  # snaps up to 2.0 boundary
    assert aligned.reason == llm_cut.reason


def test_snap_llm_cuts_drops_when_no_boundary_within_slack():
    words = [
        TranscriptWord(start=0.0, end=1.0, text="intro"),
        TranscriptWord(start=5.0, end=6.0, text="outro"),
    ]
    transcript = _bundle(words, duration=8.0)
    heuristics: list[CutSpan] = []
    llm_cut = CutSpan(start=2.0, end=2.5, reason="rambling")

    snapped = _snap_llm_cuts([llm_cut], transcript, heuristics, slack=0.2)

    assert not snapped
