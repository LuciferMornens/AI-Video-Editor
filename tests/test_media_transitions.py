import importlib.util
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import List

import pytest

import gling_local.media as media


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


def test_crossfade_minimum_overlap_enforced():
    cfg = transitions.TransitionConfig(mode="crossfade", crossfade_sec=0.005, min_clip_ratio=0.1)
    segments = [
        _make_segment(0, 0.0, 0.5),
        _make_segment(1, 0.5, 1.0),
    ]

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

    fade_in, fade_out = transitions.build_audio_fades(
        segment,
        cfg,
        is_first=False,
        is_last=False,
        prev_overlap=0.12,
        next_overlap=0.18,
    )

    assert fade_in == pytest.approx(0.0, abs=1e-6)
    assert fade_out == pytest.approx(0.18, abs=1e-6)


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


def test_crossfade_overlay_branch_avoids_double_fade(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    captured_cmds: List[List[str]] = []

    def fake_run(cmd: List[str], check: bool = False, **_: object) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(media.subprocess, "run", fake_run)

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
