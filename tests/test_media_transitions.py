import importlib.util
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import List

import pytest

import gling_local.media as media
from gling_local.types import CutSpan


_MODULE_PATH = Path(__file__).resolve().parent.parent / "gling_local" / "audio_transitions.py"
_SPEC = importlib.util.spec_from_file_location("audio_transitions_under_test", _MODULE_PATH)
assert _SPEC and _SPEC.loader
transitions = importlib.util.module_from_spec(_SPEC)
sys.modules.setdefault(_SPEC.name, transitions)
_SPEC.loader.exec_module(transitions)


def _make_segment(idx: int, start: float, end: float) -> transitions.SegmentNode:
    duration = end - start
    return transitions.SegmentNode(
        idx=idx,
        start=start,
        end=end,
        duration=duration,
        video_label=f"v{idx}",
        audio_label=f"a{idx}",
    )


def test_fade_mode_applies_fades_on_interior_segments():
    cfg = transitions.TransitionConfig(mode="fade", fade_default_sec=0.12, min_clip_ratio=0.2)
    segment = _make_segment(1, 1.0, 1.36)

    fade_in, fade_out = transitions.build_audio_fades(segment, cfg, is_first=False, is_last=False)

    assert math.isclose(fade_in, fade_out)
    assert fade_in > 0.0


def test_crossfade_plan_records_overlays_and_overlaps():
    cfg = transitions.TransitionConfig(mode="crossfade", crossfade_sec=0.18, min_clip_ratio=0.2)
    segments = [
        _make_segment(0, 0.0, 1.0),
        _make_segment(1, 1.0, 2.0),
        _make_segment(2, 2.0, 2.04),
    ]
    for seg in segments:
        seg.silence = transitions.SilenceProfile(
            leading_seconds=0.2,
            trailing_seconds=0.2,
            has_leading=True,
            has_trailing=True,
        )

    plan = transitions.build_crossfade_chain(segments, cfg)

    assert plan.audio_sequence == ["a0", "a1", "a2"]
    assert plan.prev_overlaps[1] == pytest.approx(0.18, rel=1e-3)
    assert plan.prev_overlaps[2] is None
    assert len(plan.overlays) == 1
    overlay = plan.overlays[0]
    assert overlay.segment_index == 1
    assert overlay.overlap == pytest.approx(0.18, rel=1e-3)
    assert overlay.start_time == pytest.approx(1.0 - 0.18, rel=1e-3)


def test_concat_tracks_outputs_audio_concat_for_multiple_labels():
    segments = [
        _make_segment(0, 0.0, 1.0),
        _make_segment(1, 1.0, 2.0),
        _make_segment(2, 2.0, 3.0),
    ]
    concat_filters, video_label, audio_label = transitions.concat_tracks(segments, ["a0", "a1", "a2"])

    assert len(concat_filters) == 2
    assert concat_filters[0].startswith("[v0][v1][v2]concat=n=3")
    assert concat_filters[1].startswith("[a0][a1][a2]concat=n=3")
    assert video_label == "outv"
    assert audio_label == "base_a"


def test_loudness_cache_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = transitions.TransitionConfig(loudness_match=True)
    segments = [_make_segment(0, 0.0, 2.0), _make_segment(1, 2.0, 4.0)]

    cache_path = tmp_path / "cache.json"
    cache = transitions.LoudnessCache(cache_path)

    called: List[float] = []

    def fake_measure(ffmpeg_bin: str, video_path: Path, start: float, end: float) -> float:
        called.append(start)
        return -15.0 + start

    monkeypatch.setattr(transitions, "measure_segment_loudness", fake_measure)

    transitions.apply_loudness_matching("ffmpeg", segments, Path("video.mp4"), cfg, cache)

    assert cache_path.exists()
    assert len(called) == 2

    # Second run should hit cache and avoid invoking measure again.
    called.clear()
    segments = [_make_segment(0, 0.0, 2.0), _make_segment(1, 2.0, 4.0)]
    cache = transitions.LoudnessCache(cache_path)
    transitions.apply_loudness_matching("ffmpeg", segments, Path("video.mp4"), cfg, cache)
    assert not called


def test_fade_lengths_respect_clip_ratio():
    cfg = transitions.TransitionConfig(mode="fade", fade_default_sec=0.5, min_clip_ratio=0.3)
    random.seed(0)
    for _ in range(100):
        duration = random.uniform(0.2, 5.0)
        seg = transitions.SegmentNode(0, 0.0, duration, duration, "v0", "a0")
        fade_in, fade_out = transitions.build_audio_fades(seg, cfg, is_first=False, is_last=False)
        assert fade_in <= duration * cfg.min_clip_ratio + 1e-6
        assert fade_out <= duration * cfg.min_clip_ratio + 1e-6
        if duration > 0.6:
            assert fade_in > 0.0
            assert fade_out > 0.0


def test_compute_keep_segments_preserves_breath_padding():
    cuts = [CutSpan(start=1.0, end=1.3, reason="filler", confidence=1.0)]
    keep = media.compute_keep_segments(cuts, duration=3.0)

    assert keep[0] == pytest.approx((0.0, 1.1), abs=1e-6)
    assert keep[1] == pytest.approx((1.2, 3.0), abs=1e-6)


def test_compute_keep_segments_respects_word_boundaries():
    cuts = [CutSpan(start=1.0, end=2.0, reason="silence", confidence=1.0)]
    word_bounds = [(0.0, 0.9), (2.2, 2.4)]

    keep = media.compute_keep_segments(
        cuts,
        duration=4.0,
        word_boundaries=word_bounds,
        word_guard_sec=0.05,
    )

    assert keep[0][1] >= 0.95 - 1e-6
    assert keep[1][0] <= 2.15 + 1e-6


def test_crossfade_minimum_overlap_enforced():
    cfg = transitions.TransitionConfig(mode="crossfade", crossfade_sec=0.005, min_clip_ratio=0.1)
    segments = [
        _make_segment(0, 0.0, 0.5),
        _make_segment(1, 0.5, 1.0),
    ]
    for seg in segments:
        seg.silence = transitions.SilenceProfile(
            leading_seconds=0.2,
            trailing_seconds=0.2,
            has_leading=True,
            has_trailing=True,
        )

    plan = transitions.build_crossfade_chain(segments, cfg)
    assert not plan.overlays


def test_crossfade_base_stream_has_no_fade_in_with_prev_overlap():
    cfg = transitions.TransitionConfig(
        mode="crossfade",
        fade_default_sec=0.2,
        crossfade_sec=0.18,
        min_clip_ratio=0.5,
    )
    segment = _make_segment(1, 1.0, 2.0)
    segment.silence = transitions.SilenceProfile(
        leading_seconds=0.2,
        trailing_seconds=0.2,
        has_leading=True,
        has_trailing=True,
    )

    fade_in, fade_out = transitions.build_audio_fades(
        segment,
        cfg,
        is_first=False,
        is_last=False,
        prev_overlap=0.12,
        next_overlap=0.18,
    )

    assert fade_in == pytest.approx(0.0, abs=1e-6)
    assert fade_out == pytest.approx(0.12, abs=1e-6)


def test_smart_fallback_skips_overlay_without_silence():
    cfg = transitions.TransitionConfig(mode="smart", crossfade_sec=0.18, fade_default_sec=0.12)
    segments = [
        _make_segment(0, 0.0, 1.8),
        _make_segment(1, 1.8, 3.6),
    ]
    for seg in segments:
        seg.silence = transitions.SilenceProfile(
            leading_seconds=0.0,
            trailing_seconds=0.0,
            has_leading=False,
            has_trailing=False,
        )

    smart_decisions = {
        0: {"fade_out_allowance": 0.0},
        1: {
            "fade_in_allowance": 0.0,
            "use_crossfade": False,
            "overlap_ratio": 0.0,
            "overlap_seconds": 0.0,
        },
    }

    plan = transitions.build_crossfade_chain(segments, cfg, smart_decisions=smart_decisions)

    assert not plan.overlays
    assert plan.prev_overlaps[1] is None
    assert "fallback_overlap" not in smart_decisions[1]


def test_smart_fallback_uses_available_silence_duration():
    cfg = transitions.TransitionConfig(mode="smart", crossfade_sec=0.18, fade_default_sec=0.12)
    segments = [
        _make_segment(0, 0.0, 1.8),
        _make_segment(1, 1.8, 3.6),
    ]
    segments[0].silence = transitions.SilenceProfile(
        leading_seconds=0.0,
        trailing_seconds=0.06,
        has_leading=False,
        has_trailing=True,
    )
    segments[1].silence = transitions.SilenceProfile(
        leading_seconds=0.04,
        trailing_seconds=0.0,
        has_leading=True,
        has_trailing=False,
    )

    smart_decisions = {
        0: {"fade_out_allowance": 0.0},
        1: {
            "fade_in_allowance": 0.0,
            "use_crossfade": False,
            "overlap_ratio": 0.0,
            "overlap_seconds": 0.0,
        },
    }

    plan = transitions.build_crossfade_chain(segments, cfg, smart_decisions=smart_decisions)

    assert len(plan.overlays) == 1
    assert plan.prev_overlaps[1] == pytest.approx(0.08, rel=1e-1)
    assert smart_decisions[1]["fallback_overlap"] == pytest.approx(plan.prev_overlaps[1], rel=1e-6)


def test_detect_silence_boundaries_flags_trailing_start(monkeypatch: pytest.MonkeyPatch):
    calls: List[str] = []

    def fake_run(cmd, capture_output=True, text=True, check=False):
        if not calls:
            calls.append("start")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="silence_start: 0.00")
        calls.append("end")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="silence_start: 0.00")

    monkeypatch.setattr(transitions.subprocess, "run", fake_run)

    segment = _make_segment(0, 0.0, 1.0)
    has_start, has_end = transitions.detect_silence_boundaries("ffmpeg", Path("video.mp4"), segment)

    assert has_start is True
    assert has_end is True
    assert calls == ["start", "end"]


def test_inspect_segment_edges_parses_edge_silence(monkeypatch: pytest.MonkeyPatch):
    issued: List[tuple[float, float]] = []

    def fake_run(cmd, capture_output=True, text=True, check=False):
        start_idx = cmd.index("-ss") + 1
        duration_idx = cmd.index("-t") + 1
        start = float(cmd[start_idx])
        window = float(cmd[duration_idx])
        issued.append((start, window))
        if start < 0.5:
            stderr = "silence_start: 0.00\nsilence_end: 0.08 | silence_duration: 0.08\n"
        else:
            # Simulate silence beginning 50ms before the clip ends.
            offset = max(window - 0.05, 0.0)
            stderr = f"silence_start: {offset:.2f}\n"
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=stderr)

    monkeypatch.setattr(transitions.subprocess, "run", fake_run)

    segment = _make_segment(0, 0.0, 1.0)
    profile = transitions.inspect_segment_edges("ffmpeg", Path("video.mp4"), segment, analysis_window=0.25)

    assert issued and len(issued) == 2
    assert profile.leading_seconds == pytest.approx(0.08, abs=1e-3)
    assert profile.trailing_seconds == pytest.approx(0.05, abs=1e-3)
    assert profile.has_leading is True
    assert profile.has_trailing is True


def test_fade_mode_emits_fallback_when_no_silence():
    cfg = transitions.TransitionConfig(mode="fade", fade_default_sec=0.12, min_clip_ratio=0.2)
    segment = _make_segment(0, 0.0, 2.0)
    segment.silence = transitions.SilenceProfile(leading_seconds=0.0, trailing_seconds=0.0)

    fade_in, fade_out = transitions.build_audio_fades(segment, cfg, is_first=True, is_last=False)

    assert fade_in == pytest.approx(cfg.fade_fallback_sec, abs=1e-6)
    assert fade_out == pytest.approx(cfg.fade_fallback_sec, abs=1e-6)


def test_fade_mode_respects_configured_fallback():
    cfg = transitions.TransitionConfig(
        mode="fade",
        fade_default_sec=0.2,
        min_clip_ratio=0.3,
        fade_fallback_sec=0.09,
    )
    segment = _make_segment(1, 0.0, 1.8)
    segment.silence = transitions.SilenceProfile(leading_seconds=0.0, trailing_seconds=0.0)

    fade_in, fade_out = transitions.build_audio_fades(segment, cfg, is_first=False, is_last=False)

    assert fade_in == pytest.approx(cfg.fade_fallback_sec, abs=1e-6)
    assert fade_out == pytest.approx(cfg.fade_fallback_sec, abs=1e-6)


def test_fade_mode_adds_micro_crossfade_without_silence():
    cfg = transitions.TransitionConfig(
        mode="fade",
        fade_default_sec=0.12,
        min_clip_ratio=0.5,
        fade_micro_crossfade_sec=0.05,
        fade_fallback_sec=0.05,
    )
    segments = [
        _make_segment(0, 0.0, 1.0),
        _make_segment(1, 1.0, 2.0),
    ]
    for seg in segments:
        seg.silence = transitions.SilenceProfile(leading_seconds=0.0, trailing_seconds=0.0)

    plan = transitions.build_crossfade_chain(segments, cfg)

    assert plan.next_overlaps[0] == pytest.approx(cfg.fade_micro_crossfade_sec, abs=1e-6)
    assert plan.prev_overlaps[1] == pytest.approx(cfg.fade_micro_crossfade_sec, abs=1e-6)

    first_in, first_out = transitions.build_audio_fades(
        segments[0], cfg, is_first=True, is_last=False, next_overlap=plan.next_overlaps[0]
    )
    assert first_in == pytest.approx(cfg.fade_fallback_sec, abs=1e-6)
    assert first_out == pytest.approx(0.0, abs=1e-6)

    fade_in, fade_out = transitions.build_audio_fades(
        segments[1], cfg, is_first=False, is_last=False, prev_overlap=plan.prev_overlaps[1]
    )
    assert fade_in == pytest.approx(0.0, abs=1e-6)
    assert fade_out == pytest.approx(cfg.fade_fallback_sec, abs=1e-6)


def test_fade_mode_honors_measured_silence_bounds():
    cfg = transitions.TransitionConfig(mode="fade", fade_default_sec=0.12, min_clip_ratio=0.2)
    segment = _make_segment(0, 0.0, 2.0)
    segment.silence = transitions.SilenceProfile(leading_seconds=0.04, trailing_seconds=0.03)

    fade_in, fade_out = transitions.build_audio_fades(segment, cfg, is_first=True, is_last=False)

    guard = transitions.FADE_PROFILE_GUARD_SEC
    assert fade_in == pytest.approx(max(segment.silence.leading_seconds - guard, 0.0), abs=1e-6)
    assert fade_out == pytest.approx(max(segment.silence.trailing_seconds - guard, 0.0), abs=1e-6)


def test_smart_transition_skips_crossfade_without_quiet():
    cfg = transitions.TransitionConfig(mode="smart", crossfade_sec=0.18, fade_default_sec=0.12, min_clip_ratio=0.2)
    segments = [_make_segment(0, 0.0, 1.0), _make_segment(1, 1.0, 2.0)]
    profiles = [
        transitions.SilenceProfile(leading_seconds=0.0, trailing_seconds=0.0),
        transitions.SilenceProfile(leading_seconds=0.0, trailing_seconds=0.0),
    ]

    decisions = transitions.smart_transition_decision(
        "ffmpeg",
        segments,
        Path("video.mp4"),
        cfg,
        silence_profiles=profiles,
    )

    assert decisions[1]["use_crossfade"] is False
    assert decisions[1]["overlap_ratio"] == pytest.approx(0.0)


def test_smart_crossfade_chain_skips_micro_overlap_without_silence():
    cfg = transitions.TransitionConfig(
        mode="smart",
        crossfade_sec=0.18,
        fade_default_sec=0.12,
        fade_micro_crossfade_sec=0.05,
        min_clip_ratio=0.4,
    )
    segments = [_make_segment(0, 0.0, 1.2), _make_segment(1, 1.2, 2.6)]
    profiles = [
        transitions.SilenceProfile(leading_seconds=0.0, trailing_seconds=0.0),
        transitions.SilenceProfile(leading_seconds=0.0, trailing_seconds=0.0),
    ]

    decisions = transitions.smart_transition_decision(
        "ffmpeg",
        segments,
        Path("video.mp4"),
        cfg,
        silence_profiles=profiles,
    )

    plan = transitions.build_crossfade_chain(segments, cfg, smart_decisions=decisions)

    assert plan.next_overlaps[0] is None
    assert plan.prev_overlaps[1] is None
    assert decisions[1]["use_crossfade"] is False
    assert "fallback_overlap" not in decisions[1]


def test_smart_transition_scales_overlap_with_available_quiet():
    cfg = transitions.TransitionConfig(mode="smart", crossfade_sec=0.18, fade_default_sec=0.12, min_clip_ratio=0.2)
    segments = [_make_segment(0, 0.0, 1.0), _make_segment(1, 1.0, 2.0)]
    profiles = [
        transitions.SilenceProfile(leading_seconds=0.0, trailing_seconds=0.12),
        transitions.SilenceProfile(leading_seconds=0.08, trailing_seconds=0.0),
    ]

    decisions = transitions.smart_transition_decision(
        "ffmpeg",
        segments,
        Path("video.mp4"),
        cfg,
        silence_profiles=profiles,
    )

    assert decisions[1]["use_crossfade"] is True
    assert decisions[1]["overlap_seconds"] == pytest.approx(0.09, rel=1e-3)
    assert decisions[1]["overlap_ratio"] == pytest.approx(0.09 / cfg.crossfade_sec, rel=0.05)


def test_smart_transition_allows_soft_crossfade_when_one_edge_quiet():
    cfg = transitions.TransitionConfig(mode="smart", crossfade_sec=0.18, fade_default_sec=0.12, min_clip_ratio=0.2)
    segments = [_make_segment(0, 0.0, 1.0), _make_segment(1, 1.0, 2.0)]
    profiles = [
        transitions.SilenceProfile(leading_seconds=0.0, trailing_seconds=0.14),
        transitions.SilenceProfile(leading_seconds=0.035, trailing_seconds=0.0),
    ]

    decisions = transitions.smart_transition_decision(
        "ffmpeg",
        segments,
        Path("video.mp4"),
        cfg,
        silence_profiles=profiles,
    )

    assert decisions[1]["use_crossfade"] is True
    assert decisions[1]["overlap_seconds"] == pytest.approx(0.045, rel=1e-2)


def test_smart_minimum_fades_applied_when_no_silence():
    cfg = transitions.TransitionConfig(
        mode="smart",
        crossfade_sec=0.18,
        fade_default_sec=0.12,
        fade_fallback_sec=0.06,
        min_clip_ratio=0.25,
    )
    segments = [_make_segment(0, 0.0, 1.2), _make_segment(1, 1.2, 2.4)]
    profiles = [
        transitions.SilenceProfile(leading_seconds=0.0, trailing_seconds=0.0),
        transitions.SilenceProfile(leading_seconds=0.0, trailing_seconds=0.0),
    ]

    decisions = transitions.smart_transition_decision(
        "ffmpeg",
        segments,
        Path("video.mp4"),
        cfg,
        silence_profiles=profiles,
    )

    first_in, first_out = transitions.build_audio_fades(
        segments[0],
        cfg,
        is_first=True,
        is_last=False,
        prev_overlap=None,
        next_overlap=None,
        smart_decision=decisions[0],
    )

    second_in, second_out = transitions.build_audio_fades(
        segments[1],
        cfg,
        is_first=False,
        is_last=True,
        prev_overlap=None,
        next_overlap=None,
        smart_decision=decisions[1],
    )

    expected_micro = max(
        transitions.SMART_EDGE_ALLOWANCE_SEC - transitions.FADE_PROFILE_GUARD_SEC,
        0.0,
    )
    assert first_out == pytest.approx(expected_micro, rel=1e-2)
    assert second_in == pytest.approx(expected_micro, rel=1e-2)
    assert decisions[0]["fade_out_allowance"] >= transitions.SMART_EDGE_ALLOWANCE_SEC * 0.99
    assert decisions[1]["min_fade_in"] >= transitions.SMART_MIN_FADE_SEC


def test_render_video_with_cuts_collects_transition_debug(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    def fake_collect(
        ffmpeg_bin: str,
        video_path: Path,
        segments: List[transitions.SegmentNode],
        *_args,
        **_kwargs,
    ) -> List[transitions.SilenceProfile]:
        profiles = []
        for seg in segments:
            profile = transitions.SilenceProfile(
                leading_seconds=0.15,
                trailing_seconds=0.15,
                has_leading=True,
                has_trailing=True,
            )
            seg.silence = profile
            profiles.append(profile)
        return profiles

    monkeypatch.setattr(media, "collect_silence_profiles", fake_collect)

    def fake_run(cmd: List[str], check: bool = False, **_: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(media.subprocess, "run", fake_run)

    input_video = tmp_path / "input.mp4"
    input_video.write_bytes(b"0")
    output_video = tmp_path / "out.mp4"

    debug_records: List[dict] = []
    media.render_video_with_cuts(
        input_video,
        [(0.0, 1.0), (1.0, 2.0)],
        output_video,
        transition_mode="fade",
        transition_debug=debug_records,
    )

    assert len(debug_records) == 2
    assert debug_records[0]["mode"] == "fade"
    assert "fade_in" in debug_records[0]
    assert debug_records[0]["silence"]["trailing_seconds"] == pytest.approx(0.15, abs=1e-6)


def test_crossfade_overlay_branch_avoids_double_fade(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    captured_cmds: List[List[str]] = []

    def fake_run(cmd: List[str], check: bool = False, **_: object) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(media.subprocess, "run", fake_run)

    def fake_collect(ffmpeg_bin: str, video_path: Path, segments: List[transitions.SegmentNode], *_args, **_kwargs):
        profiles = []
        for seg in segments:
            profile = transitions.SilenceProfile(
                leading_seconds=0.2,
                trailing_seconds=0.2,
                has_leading=True,
                has_trailing=True,
            )
            seg.silence = profile
            profiles.append(profile)
        return profiles

    monkeypatch.setattr(media, "collect_silence_profiles", fake_collect)

    input_video = tmp_path / "input.mp4"
    output_video = tmp_path / "out.mp4"

    media.render_video_with_cuts(
        input_video,
        [(0.0, 1.0), (1.0, 2.0)],
        output_video,
        transition_mode="crossfade",
    )

    assert captured_cmds
    ffmpeg_cmd = captured_cmds[-1]
    filter_complex_idx = ffmpeg_cmd.index("-filter_complex")
    filter_graph = ffmpeg_cmd[filter_complex_idx + 1]

    assert "[a1_raw]asplit=2[a1_prefade][a1_overlay]" in filter_graph
    assert "[a1_base]asplit" not in filter_graph
