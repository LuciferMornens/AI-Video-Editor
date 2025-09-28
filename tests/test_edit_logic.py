from __future__ import annotations

import array
import wave
from pathlib import Path

import pytest

from gling_local import edit_logic
from gling_local.config import PipelineConfig, ProtectedTerm
from gling_local.types import CutSpan, TranscriptBundle, TranscriptSegment, TranscriptWord


def _bundle_from_segments(*segments: TranscriptSegment) -> TranscriptBundle:
    duration = max((seg.end for seg in segments), default=0.0)
    return TranscriptBundle(duration=duration, language="en", segments=list(segments))


def test_detect_filler_cuts_respects_adjacent_words():
    config = PipelineConfig(filler_padding_sec=0.15)
    words = [
        TranscriptWord(start=0.0, end=0.2, text="there"),
        TranscriptWord(start=0.21, end=0.4, text="er"),
        TranscriptWord(start=0.41, end=0.6, text="now"),
    ]
    segment = TranscriptSegment(start=0.0, end=0.6, text="there er now", words=words)
    bundle = _bundle_from_segments(segment)

    cuts = edit_logic.detect_filler_cuts(bundle, config)

    assert len(cuts) == 1
    cut = cuts[0]
    assert cut.reason == "filler:er"
    assert cut.start <= words[1].start
    assert cut.end >= words[1].end
    assert cut.start >= words[0].end
    assert cut.end <= words[2].start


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


def test_build_utterance_windows_returns_deduped_segments():
    segments = [
        TranscriptSegment(
            start=0.0,
            end=2.5,
            text="Intro line",
            words=[],
            utterance_id="utt-1",
        ),
        TranscriptSegment(
            start=2.5,
            end=4.0,
            text="Quick aside",
            words=[],
            utterance_id="utt-2",
        ),
        TranscriptSegment(
            start=2.5,
            end=4.0,
            text="Duplicate",
            words=[],
            utterance_id="utt-2",
        ),
    ]
    bundle = _bundle_from_segments(*segments)

    windows = edit_logic.build_utterance_windows(bundle, min_duration=1.0)

    assert len(windows) == 2
    assert windows[0].start == pytest.approx(0.0)
    assert windows[0].end == pytest.approx(2.5)
    assert windows[0].reason == "utterance"
    assert windows[1].start == pytest.approx(2.5)
    assert windows[1].end == pytest.approx(4.0)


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


def test_detect_protected_term_mispronunciations_flags_variant():
    config = PipelineConfig(
        protected_terms=[ProtectedTerm(canonical="acme", variants=["acnee"], max_start_sec=None)],
        protected_padding_sec=0.2,
    )
    words = [
        TranscriptWord(start=0.0, end=0.5, text="Welcome"),
        TranscriptWord(start=0.5, end=1.0, text="to"),
        TranscriptWord(start=1.0, end=1.5, text="Acnee"),
        TranscriptWord(start=1.5, end=2.0, text="launch"),
    ]
    segment = TranscriptSegment(start=0.0, end=2.0, text="Welcome to Acnee launch", words=words)
    bundle = _bundle_from_segments(segment)

    cuts = edit_logic.detect_protected_term_mispronunciations(bundle, config)

    assert len(cuts) == 1
    cut = cuts[0]
    assert cut.reason == "branding_mispronunciation:acme"
    assert cut.start < words[2].start
    assert cut.end > words[2].end


def _write_pcm(path, samples, sample_rate=16000):
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.tobytes())


def test_refine_filler_cuts_with_audio_extends_trailing_fillers(tmp_path):
    sample_rate = 16000
    samples = array.array("h")

    def add_segment(amplitude: int, duration: float) -> None:
        count = max(1, int(round(duration * sample_rate)))
        samples.extend([amplitude] * count)

    add_segment(0, 0.5)  # lead-in silence
    add_segment(9000, 0.34)  # actual filler stretches beyond transcript end
    add_segment(0, 0.16)  # pause before next word
    add_segment(12000, 0.4)  # next spoken line

    audio_path = tmp_path / "filler.wav"
    _write_pcm(audio_path, samples, sample_rate)

    words = [
        TranscriptWord(start=0.0, end=0.5, text="intro"),
        TranscriptWord(start=0.5, end=0.8, text="um"),
        TranscriptWord(start=1.0, end=1.3, text="see"),
    ]
    segment = TranscriptSegment(start=0.0, end=1.5, text="intro um see", words=words)
    bundle = _bundle_from_segments(segment)

    cut = CutSpan(start=0.5, end=0.8, reason="filler:um")
    config = PipelineConfig(
        filler_waveform_expand=True,
        filler_waveform_threshold_db=-40.0,
        filler_waveform_min_silence_sec=0.02,
        filler_waveform_max_extra_sec=0.3,
        filler_waveform_window_sec=0.3,
    )

    refined = edit_logic.refine_filler_cuts_with_audio(
        bundle,
        audio_path,
        [cut],
        config,
    )

    assert len(refined) == 1
    refined_cut = refined[0]
    assert refined_cut.end == pytest.approx(0.84, abs=0.02)
    assert refined_cut.end > cut.end
    assert refined_cut.end <= 1.0


def test_refine_filler_cuts_with_audio_preserves_adjacent_speech():
    sample_rate = 16000
    samples = array.array("h")

    def add_segment(amplitude: int, duration: float) -> None:
        count = max(1, int(round(duration * sample_rate)))
        samples.extend([amplitude] * count)

    add_segment(11000, 0.4)  # preceding speech
    add_segment(9000, 0.3)  # filler span
    add_segment(12000, 0.5)  # immediate speech with no pause

    words = [
        TranscriptWord(start=0.0, end=0.4, text="hi"),
        TranscriptWord(start=0.4, end=0.7, text="um"),
        TranscriptWord(start=0.7, end=1.2, text="access"),
    ]
    segment = TranscriptSegment(start=0.0, end=1.2, text="hi um access", words=words)
    bundle = _bundle_from_segments(segment)

    cut = CutSpan(start=0.4, end=0.7, reason="filler:um")
    config = PipelineConfig(
        filler_waveform_expand=True,
        filler_waveform_threshold_db=-40.0,
        filler_waveform_min_silence_sec=0.02,
        filler_waveform_max_extra_sec=0.25,
        filler_waveform_window_sec=0.25,
    )

    refined = edit_logic.refine_filler_cuts_with_audio(
        bundle,
        Path("dummy.wav"),
        [cut],
        config,
        audio_cache=(sample_rate, samples),
    )

    assert len(refined) == 1
    refined_cut = refined[0]
    tolerance = 1.0 / sample_rate
    assert refined_cut.start == pytest.approx(cut.start, abs=tolerance)
    assert refined_cut.end == pytest.approx(cut.end, abs=tolerance)


def test_refine_pause_cuts_with_audio_filters_non_silence(tmp_path):
    sample_rate = 16000
    samples = array.array("h")

    def add_segment(amplitude: int, duration: float) -> None:
        count = max(1, int(round(duration * sample_rate)))
        samples.extend([amplitude] * count)

    add_segment(0, 0.3)  # silence
    add_segment(9000, 0.4)  # spoken audio (should not be treated as pause)
    add_segment(0, 0.5)  # genuine pause

    audio_path = tmp_path / "pause.wav"
    _write_pcm(audio_path, samples, sample_rate)

    noisy_cut = CutSpan(start=0.3, end=0.6, reason="silence")
    quiet_cut = CutSpan(start=0.7, end=1.0, reason="silence")

    config = PipelineConfig(
        pause_waveform_validate=True,
        pause_waveform_min_silence_sec=0.05,
        pause_waveform_threshold_db=-40.0,
        pause_waveform_quiet_ratio=0.9,
    )

    refined = edit_logic.refine_pause_cuts_with_audio(
        audio_path,
        [noisy_cut, quiet_cut],
        config,
    )

    assert len(refined) == 1
    assert refined[0].start == pytest.approx(0.7, abs=0.02)
    assert refined[0].end == pytest.approx(1.0, abs=0.02)


def test_filter_short_keep_cuts_drops_boundary():
    cuts = [
        CutSpan(start=5.0, end=6.0, reason="silence"),
        CutSpan(start=6.5, end=7.2, reason="silence"),
        CutSpan(start=8.0, end=9.0, reason="silence"),
    ]
    filtered = edit_logic.filter_short_keep_cuts(cuts, total_duration=12.0, min_keep=0.8)
    assert len(filtered) == 2
    assert all(c.start >= 6.5 for c in filtered)


def test_filter_short_keep_cuts_preserves_filler_over_silence():
    cuts = [
        CutSpan(start=0.0, end=1.0, reason="silence"),
        CutSpan(start=5.0, end=5.3, reason="filler:um"),
        CutSpan(start=5.32, end=5.8, reason="silence"),
        CutSpan(start=7.0, end=7.6, reason="silence"),
    ]
    filtered = edit_logic.filter_short_keep_cuts(cuts, total_duration=12.0, min_keep=0.5)

    reasons = [cut.reason for cut in filtered]
    assert any(reason.startswith("filler:um") for reason in reasons)
    assert all(not (cut.start == 5.32 and cut.end == 5.8) for cut in filtered)


def test_filter_short_keep_cuts_coalesces_adjacent_fillers():
    cuts = [
        CutSpan(start=5.0, end=5.25, reason="filler:um"),
        CutSpan(start=5.32, end=5.55, reason="filler:uh"),
    ]

    filtered = edit_logic.filter_short_keep_cuts(cuts, total_duration=10.0, min_keep=0.4)

    assert len(filtered) == 1
    combined = filtered[0]
    assert combined.start == pytest.approx(5.0)
    assert combined.end == pytest.approx(5.55)
    assert {token.strip() for token in combined.reason.split(",")} == {"filler:um", "filler:uh"}


def test_detect_filler_cuts_preserves_structural_so():
    config = PipelineConfig(filler_padding_sec=0.1)
    words = [
        TranscriptWord(start=0.0, end=0.4, text="Privacy"),
        TranscriptWord(start=0.4, end=0.6, text="issues"),
        TranscriptWord(start=0.6, end=0.8, text="so"),
        TranscriptWord(start=0.8, end=1.2, text="I"),
        TranscriptWord(start=1.2, end=1.6, text="always"),
    ]
    segment = TranscriptSegment(start=0.0, end=1.6, text="Privacy issues so I always", words=words)
    bundle = _bundle_from_segments(segment)

    cuts = edit_logic.detect_filler_cuts(bundle, config)
    assert all("so" not in cut.reason for cut in cuts)


def test_detect_filler_cuts_removes_filler_so_sequence():
    config = PipelineConfig(filler_padding_sec=0.1)
    words = [
        TranscriptWord(start=0.0, end=0.2, text="um"),
        TranscriptWord(start=0.22, end=0.4, text="so"),
        TranscriptWord(start=0.42, end=0.6, text="uh"),
    ]
    segment = TranscriptSegment(start=0.0, end=0.6, text="um so uh", words=words)
    bundle = _bundle_from_segments(segment)

    cuts = edit_logic.detect_filler_cuts(bundle, config)
    assert any("filler:so" in cut.reason for cut in cuts)


def test_detect_filler_cuts_extends_structural_so_before_filler():
    config = PipelineConfig(filler_words=["um", "uh"], filler_padding_sec=0.12)
    words = [
        TranscriptWord(start=0.0, end=0.25, text="So"),
        TranscriptWord(start=0.27, end=0.6, text="um"),
        TranscriptWord(start=0.65, end=1.0, text="continue"),
    ]
    segment = TranscriptSegment(start=0.0, end=1.0, text="So um continue", words=words)
    bundle = _bundle_from_segments(segment)

    cuts = edit_logic.detect_filler_cuts(bundle, config)
    assert len(cuts) == 1
    cut = cuts[0]
    assert cut.start == pytest.approx(0.0, abs=1e-3)
    assert cut.end >= 0.6
    assert "filler:so" in cut.reason
