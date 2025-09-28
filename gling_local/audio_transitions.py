from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


LOGGER = logging.getLogger(__name__)

FADE_PROFILE_GUARD_SEC = 0.01
"""Seconds of measured silence to hold back to avoid touching speech when tapering."""

MIN_CLICK_FADE_SEC = 0.008
"""Smallest fade duration we will emit when only trace amounts of silence exist."""

SMART_EDGE_ALLOWANCE_SEC = 0.02
"""Extra taper we allow past measured silence in smart mode to ease harsh seams."""

SMART_MIN_FADE_SEC = 0.045
"""Floor for smart-mode fades when little-to-no silence exists around cuts."""

SMART_MAX_FADE_MULTIPLIER = 1.4
"""Maximum expansion factor applied to the configured default fade in smart mode."""

SMART_MIN_COMBINED_SILENCE_SEC = 0.08
"""Combined leading/trailing silence below this triggers additional smart tapering."""

SMART_SCARCITY_BOOST = 0.4
"""Boost factor for additional fade length when silence is scarce."""

SMART_MIN_FALLBACK_OVERLAP_SEC = 0.12
"""Minimum crossfade duration we enforce when synthesizing an overlap."""

_FALLBACK_SILENCE_RATIO = 0.5
"""When silence is scarce, at most this portion is used for the taper."""
try:
    from .audio_silence import (
    MIN_ANALYSIS_WINDOW_SEC,
    MIN_FADE_FLOOR_SEC,
    MIN_EDGE_SILENCE_FOR_OVERLAY_SEC,
    MIN_OVERLAP_SEC,
    MIN_SILENCE_RUN_SEC,
    SilenceProfile,
    collect_silence_profiles,
        inspect_segment_edges,
    )
except ImportError:  # pragma: no cover - allow direct execution in tests
    import importlib.util
    import sys

    _SILENCE_SPEC = importlib.util.spec_from_file_location(
        "audio_silence",
        Path(__file__).resolve().parent / "audio_silence.py",
    )
    if _SILENCE_SPEC is None or _SILENCE_SPEC.loader is None:  # pragma: no cover - defensive
        raise
    _silence_module = importlib.util.module_from_spec(_SILENCE_SPEC)
    sys.modules.setdefault("audio_silence", _silence_module)
    _SILENCE_SPEC.loader.exec_module(_silence_module)

    MIN_ANALYSIS_WINDOW_SEC = _silence_module.MIN_ANALYSIS_WINDOW_SEC
    MIN_FADE_FLOOR_SEC = _silence_module.MIN_FADE_FLOOR_SEC
    MIN_EDGE_SILENCE_FOR_OVERLAY_SEC = _silence_module.MIN_EDGE_SILENCE_FOR_OVERLAY_SEC
    MIN_OVERLAP_SEC = _silence_module.MIN_OVERLAP_SEC
    MIN_SILENCE_RUN_SEC = _silence_module.MIN_SILENCE_RUN_SEC
    SilenceProfile = _silence_module.SilenceProfile
    collect_silence_profiles = _silence_module.collect_silence_profiles
    inspect_segment_edges = _silence_module.inspect_segment_edges


@dataclass
class TransitionConfig:
    """Audio transition configuration shared across render paths."""

    mode: str = "fade"
    fade_default_sec: float = 0.12
    crossfade_sec: float = 0.18
    min_clip_ratio: float = 0.2
    loudness_match: bool = False
    curve: str = "sine"
    fade_fallback_sec: float = 0.06
    fade_micro_crossfade_sec: float = 0.05


@dataclass
class SegmentNode:
    idx: int
    start: float
    end: float
    duration: float
    video_label: str
    audio_label: str
    loudness_lufs: Optional[float] = None
    gain_db: float = 0.0
    silence: Optional[SilenceProfile] = None


@dataclass
class CrossfadeOverlay:
    """Represents an overlay slice from a segment used to crossfade earlier."""

    segment_index: int
    overlap: float
    start_time: float


@dataclass
class CrossfadePlan:
    overlays: List[CrossfadeOverlay]
    audio_sequence: List[str]
    prev_overlaps: List[Optional[float]]
    next_overlaps: List[Optional[float]]


class LoudnessCache:
    """Simple JSON-backed cache storing LUFS readings keyed by segment bounds."""

    def __init__(self, cache_path: Optional[Path]) -> None:
        self.cache_path = cache_path
        self._dirty = False
        self._data: Dict[str, float] = {}
        if cache_path and cache_path.exists():
            try:
                self._data = json.loads(cache_path.read_text())
            except Exception as exc:  # pragma: no cover - defensive logging only
                LOGGER.debug("Failed to read loudness cache %s: %s", cache_path, exc)

    def get(self, key: str) -> Optional[float]:
        return self._data.get(key)

    def set(self, key: str, value: float) -> None:
        if key not in self._data:
            self._data[key] = value
            self._dirty = True

    def flush(self) -> None:
        if not self._dirty or not self.cache_path:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._data, indent=2))
        except Exception as exc:  # pragma: no cover - defensive logging only
            LOGGER.debug("Failed to write loudness cache %s: %s", self.cache_path, exc)


def build_segment_nodes(keep_segments: List[Tuple[float, float]]) -> List[SegmentNode]:
    segments: List[SegmentNode] = []
    for idx, (start, end) in enumerate(keep_segments):
        duration = max(0.0, end - start)
        segments.append(
            SegmentNode(
                idx=idx,
                start=start,
                end=end,
                duration=duration,
                video_label=f"v{idx}",
                audio_label=f"a{idx}",
            )
        )
    return segments


def _trim_fade_for_profile(
    requested: float,
    available_silence: float,
    guard_sec: float,
    fallback_sec: float,
    allowance: float = 0.0,
) -> float:
    """Clamp a fade duration so it never extends past the measured silence."""

    if requested <= 0.0:
        return 0.0

    safe_available = max(available_silence - guard_sec + allowance, 0.0)
    if safe_available > 0.0:
        return min(requested, safe_available)

    fallback = max(fallback_sec, guard_sec, MIN_FADE_FLOOR_SEC)
    return min(requested, fallback)


def build_audio_fades(
    segment: SegmentNode,
    transition_cfg: TransitionConfig,
    is_first: bool,
    is_last: bool,
    prev_overlap: Optional[float] = None,
    next_overlap: Optional[float] = None,
    smart_decision: Optional[Dict[str, object]] = None,
) -> Tuple[float, float]:
    fade_in = 0.0
    fade_out = 0.0

    max_fade = segment.duration * transition_cfg.min_clip_ratio

    if transition_cfg.mode == "smart":
        dynamic_cap = min(
            transition_cfg.fade_default_sec * SMART_MAX_FADE_MULTIPLIER,
            max(transition_cfg.fade_default_sec, segment.duration * 0.24),
            segment.duration * 0.5,
        )
    else:
        dynamic_cap = min(
            transition_cfg.fade_default_sec,
            max(0.015, segment.duration * 0.12),
        )

    min_fade_in = 0.0
    min_fade_out = 0.0
    fade_in_allowance = 0.0
    fade_out_allowance = 0.0
    if transition_cfg.mode == "smart" and smart_decision:
        min_fade_in = float(smart_decision.get("min_fade_in", 0.0) or 0.0)
        min_fade_out = float(smart_decision.get("min_fade_out", 0.0) or 0.0)
        fade_in_allowance = float(smart_decision.get("fade_in_allowance", 0.0) or 0.0)
        fade_out_allowance = float(smart_decision.get("fade_out_allowance", 0.0) or 0.0)

    if transition_cfg.mode == "fade":
        max_allowed = segment.duration / 2.0
        base_fade = min(transition_cfg.fade_default_sec, max_fade, max_allowed)
        if base_fade > 0:
            fade_in = base_fade
            fade_out = base_fade
    elif transition_cfg.mode in {"crossfade", "smart"}:
        fade_out_target = next_overlap if next_overlap is not None else transition_cfg.fade_default_sec

        if is_first:
            fade_in = min(transition_cfg.fade_default_sec, max_fade)
        elif prev_overlap is None:
            fade_in = min(transition_cfg.fade_default_sec, max_fade)
        else:
            fade_in = 0.0

        if is_last:
            fade_out = min(transition_cfg.fade_default_sec, max_fade)
        else:
            fade_out = min(fade_out_target, max_fade)

    fallback_overlap = 0.0
    if smart_decision:
        fallback_overlap = float(smart_decision.get("fallback_overlap", 0.0) or 0.0)

    if transition_cfg.mode == "smart" and fallback_overlap > 0.0:
        if prev_overlap is not None:
            fade_in = max(fade_in, min(fallback_overlap, dynamic_cap))
        if next_overlap is not None:
            fade_out = max(fade_out, min(fallback_overlap, dynamic_cap))

    if min_fade_in > 0.0 and fade_in < min_fade_in and prev_overlap is None:
        fade_in = min_fade_in
    if min_fade_out > 0.0 and fade_out < min_fade_out and next_overlap is None:
        fade_out = min_fade_out

    fade_in = min(fade_in, dynamic_cap)
    fade_out = min(fade_out, dynamic_cap)

    profile = segment.silence
    if profile:
        fallback_cap = min(
            transition_cfg.fade_fallback_sec,
            segment.duration * 0.5,
            transition_cfg.fade_default_sec,
        )

        if fade_in > 0 and prev_overlap is None:
            fade_in = _trim_fade_for_profile(
                fade_in,
                profile.leading_seconds,
                FADE_PROFILE_GUARD_SEC,
                fallback_cap,
                (fade_in_allowance if transition_cfg.mode == "smart" else 0.0),
            )

        if fade_out > 0 and next_overlap is None:
            fade_out = _trim_fade_for_profile(
                fade_out,
                profile.trailing_seconds,
                FADE_PROFILE_GUARD_SEC,
                fallback_cap,
                (fade_out_allowance if transition_cfg.mode == "smart" else 0.0),
            )

    if transition_cfg.mode == "fade":
        if prev_overlap:
            fade_in = 0.0
        if next_overlap:
            fade_out = 0.0

    return fade_in, fade_out


def get_ffmpeg_curve(curve: str) -> str:
    curve_map = {
        "linear": "tri",
        "sine": "qsin",
        "log": "log",
    }
    return curve_map.get(curve, "qsin")


def detect_silence_boundaries(
    ffmpeg_bin: str,
    video_path: Path,
    segment: SegmentNode,
    threshold_sec: float = 0.1,
) -> Tuple[bool, bool]:
    analysis_window = max(threshold_sec * 2.5, MIN_ANALYSIS_WINDOW_SEC)
    profile = inspect_segment_edges(
        ffmpeg_bin,
        video_path,
        segment,
        analysis_window=analysis_window,
        min_silence_sec=max(threshold_sec, MIN_SILENCE_RUN_SEC),
    )
    return profile.has_leading, profile.has_trailing


def _calculate_overlap_seconds(
    current_seg: SegmentNode,
    next_seg: SegmentNode,
    transition_cfg: TransitionConfig,
    desired_ratio: float = 1.0,
    allow_soft_edges: bool = False,
) -> float:
    if transition_cfg.crossfade_sec <= 0:
        return 0.0

    trailing = current_seg.silence.trailing_seconds if current_seg.silence else 0.0
    leading = next_seg.silence.leading_seconds if next_seg.silence else 0.0

    trailing = max(trailing, 0.0)
    leading = max(leading, 0.0)

    if (
        trailing < MIN_EDGE_SILENCE_FOR_OVERLAY_SEC
        or leading < MIN_EDGE_SILENCE_FOR_OVERLAY_SEC
    ):
        if not allow_soft_edges:
            return 0.0
        combined = trailing + leading
        if combined < max(MIN_OVERLAP_SEC, MIN_EDGE_SILENCE_FOR_OVERLAY_SEC * 1.2):
            return 0.0
        soft_threshold = MIN_EDGE_SILENCE_FOR_OVERLAY_SEC * 0.6
        if trailing < soft_threshold or leading < soft_threshold:
            return 0.0

    base_target = transition_cfg.crossfade_sec * max(0.0, min(desired_ratio, 1.0))
    if base_target <= 0.0:
        return 0.0

    segment_bounds = (
        current_seg.duration * transition_cfg.min_clip_ratio,
        next_seg.duration * transition_cfg.min_clip_ratio,
    )

    guard = FADE_PROFILE_GUARD_SEC
    trailing_allowance = SMART_EDGE_ALLOWANCE_SEC if allow_soft_edges else 0.0
    leading_allowance = SMART_EDGE_ALLOWANCE_SEC if allow_soft_edges else 0.0

    safe_trailing = max(trailing - guard + trailing_allowance, 0.0)
    safe_leading = max(leading - guard + leading_allowance, 0.0)
    if safe_trailing <= 0.0 or safe_leading <= 0.0:
        return 0.0

    silence_caps = (
        safe_trailing,
        safe_leading,
        max(trailing + leading - 2 * guard + trailing_allowance + leading_allowance, 0.0),
    )

    overlap = min(
        base_target,
        transition_cfg.crossfade_sec,
        *segment_bounds,
        *silence_caps,
    )

    if overlap < MIN_FADE_FLOOR_SEC:
        return 0.0

    return max(0.0, overlap)


def _compute_smart_min_fade(
    prev_seg: SegmentNode,
    next_seg: SegmentNode,
    transition_cfg: TransitionConfig,
) -> Tuple[float, float]:
    prev_profile = prev_seg.silence or SilenceProfile()
    next_profile = next_seg.silence or SilenceProfile()

    trailing = max(prev_profile.trailing_seconds, 0.0)
    leading = max(next_profile.leading_seconds, 0.0)
    combined = trailing + leading

    scarcity = max(SMART_MIN_COMBINED_SILENCE_SEC - combined, 0.0)
    fallback = max(MIN_FADE_FLOOR_SEC, transition_cfg.fade_fallback_sec)
    base = fallback + scarcity * SMART_SCARCITY_BOOST
    max_cap = min(
        transition_cfg.fade_default_sec * SMART_MAX_FADE_MULTIPLIER,
        max(transition_cfg.fade_default_sec, fallback),
    )
    target = min(max(base, SMART_MIN_FADE_SEC), max_cap)

    return target, combined


def smart_transition_decision(
    ffmpeg_bin: str,
    segments: List[SegmentNode],
    video_path: Path,
    transition_cfg: TransitionConfig,
    silence_threshold_sec: float = 0.1,
    silence_profiles: Optional[List[SilenceProfile]] = None,
) -> Dict[int, Dict[str, object]]:
    decisions: Dict[int, Dict[str, object]] = {}
    analysis_window = max(silence_threshold_sec * 2.5, MIN_ANALYSIS_WINDOW_SEC)
    min_silence = max(silence_threshold_sec, MIN_SILENCE_RUN_SEC)

    profiles = silence_profiles
    if profiles is None:
        profiles = collect_silence_profiles(
            ffmpeg_bin,
            video_path,
            segments,
            analysis_window=analysis_window,
            min_silence_sec=min_silence,
        )
    else:
        # Ensure segment objects carry the provided profiles for downstream fade logic.
        for seg, profile in zip(segments, profiles):
            seg.silence = profile

    if not profiles:
        profiles = [seg.silence or SilenceProfile() for seg in segments]

    if len(profiles) < len(segments):
        profiles = list(profiles) + [SilenceProfile() for _ in range(len(segments) - len(profiles))]

    for i, seg in enumerate(segments):
        profile = profiles[i] if i < len(profiles) else seg.silence or SilenceProfile()
        seg.silence = profile

        decision = decisions.setdefault(i, {})
        decision.setdefault("min_fade_in", 0.0)
        decision.setdefault("min_fade_out", 0.0)
        decision.setdefault("fade_in_allowance", 0.0)
        decision.setdefault("fade_out_allowance", 0.0)

        if i == 0 or transition_cfg.crossfade_sec <= 0:
            use_crossfade = False
            overlap_ratio = 0.0
            overlap_seconds = 0.0
        else:
            prev_seg = segments[i - 1]
            overlap_seconds = _calculate_overlap_seconds(
                prev_seg,
                seg,
                transition_cfg,
                desired_ratio=1.0,
                allow_soft_edges=transition_cfg.mode == "smart",
            )

            if overlap_seconds <= 0.0:
                use_crossfade = False
                overlap_ratio = 0.0
            else:
                overlap_ratio = overlap_seconds / transition_cfg.crossfade_sec
                use_crossfade = True

            if transition_cfg.mode == "smart" and overlap_seconds <= MIN_FADE_FLOOR_SEC:
                prev_decision = decisions.setdefault(i - 1, {})
                prev_decision.setdefault("min_fade_in", 0.0)
                prev_decision.setdefault("min_fade_out", 0.0)
                prev_decision.setdefault("fade_in_allowance", 0.0)
                prev_decision.setdefault("fade_out_allowance", 0.0)

                target_fade, combined_silence = _compute_smart_min_fade(prev_seg, seg, transition_cfg)
                prev_decision["min_fade_out"] = max(prev_decision["min_fade_out"], target_fade)
                decision["min_fade_in"] = max(decision["min_fade_in"], target_fade)

                if combined_silence < SMART_MIN_COMBINED_SILENCE_SEC:
                    prev_decision["fade_out_allowance"] = max(
                        prev_decision["fade_out_allowance"], SMART_EDGE_ALLOWANCE_SEC
                    )
                    decision["fade_in_allowance"] = max(
                        decision["fade_in_allowance"], SMART_EDGE_ALLOWANCE_SEC
                    )

        if transition_cfg.mode == "smart" and i == 0:
            decision["min_fade_in"] = max(decision["min_fade_in"], transition_cfg.fade_fallback_sec)

        decision.update(
            {
                "use_crossfade": use_crossfade,
                "overlap_ratio": min(overlap_ratio, 1.0),
                "has_silence_start": profile.has_leading,
                "has_silence_end": profile.has_trailing,
                "leading_silence": profile.leading_seconds,
                "trailing_silence": profile.trailing_seconds,
                "overlap_seconds": overlap_seconds,
            }
        )

    return decisions


def build_crossfade_chain(
    segments: List[SegmentNode],
    transition_cfg: TransitionConfig,
    smart_decisions: Optional[Dict[int, Dict[str, object]]] = None,
) -> CrossfadePlan:
    if not segments:
        return CrossfadePlan([], [], [], [])

    audio_sequence = [seg.audio_label for seg in segments]
    prev_overlaps: List[Optional[float]] = [None] * len(segments)
    next_overlaps: List[Optional[float]] = [None] * len(segments)
    overlays: List[CrossfadeOverlay] = []

    if len(segments) == 1:
        return CrossfadePlan(overlays, audio_sequence, prev_overlaps, next_overlaps)

    smart_decisions = smart_decisions or {}

    timeline_start = 0.0
    segment_starts: List[float] = []
    for seg in segments:
        segment_starts.append(timeline_start)
        timeline_start += seg.duration

    if transition_cfg.mode == "fade":
        micro = max(transition_cfg.fade_micro_crossfade_sec, 0.0)
        if micro <= MIN_FADE_FLOOR_SEC:
            return CrossfadePlan(overlays, audio_sequence, prev_overlaps, next_overlaps)

        for i in range(len(segments) - 1):
            curr = segments[i]
            next_seg = segments[i + 1]
            trailing = curr.silence.trailing_seconds if curr.silence else 0.0
            leading = next_seg.silence.leading_seconds if next_seg.silence else 0.0

            safe_trailing = max(trailing - FADE_PROFILE_GUARD_SEC, 0.0)
            safe_leading = max(leading - FADE_PROFILE_GUARD_SEC, 0.0)

            if safe_trailing > MIN_FADE_FLOOR_SEC or safe_leading > MIN_FADE_FLOOR_SEC:
                continue

            overlap = min(
                micro,
                curr.duration * transition_cfg.min_clip_ratio,
                next_seg.duration * transition_cfg.min_clip_ratio,
            )

            if overlap <= MIN_FADE_FLOOR_SEC:
                continue

            prev_overlaps[i + 1] = overlap
            next_overlaps[i] = overlap
            start_time = max(segment_starts[i + 1] - overlap, 0.0)
            overlays.append(
                CrossfadeOverlay(segment_index=i + 1, overlap=overlap, start_time=start_time)
            )

        return CrossfadePlan(overlays, audio_sequence, prev_overlaps, next_overlaps)

    for i in range(len(segments) - 1):
        curr = segments[i]
        next_seg = segments[i + 1]

        decision = smart_decisions.get(i + 1)
        if transition_cfg.mode == "smart":
            should_crossfade = bool(decision and decision.get("use_crossfade", False))
            desired_ratio = decision.get("overlap_ratio", 1.0) if decision else 0.0
            overlap_seconds = (
                decision.get("overlap_seconds", 0.0) if decision else 0.0
            )
        else:
            should_crossfade = True
            desired_ratio = 1.0
            overlap_seconds = 0.0

        if overlap_seconds <= 0.0:
            overlap_seconds = _calculate_overlap_seconds(
                curr,
                next_seg,
                transition_cfg,
                desired_ratio=desired_ratio,
                allow_soft_edges=transition_cfg.mode == "smart",
            )

        if decision is not None:
            decision["applied_overlap"] = overlap_seconds

        fallback_overlap = None

        if not should_crossfade or overlap_seconds <= MIN_FADE_FLOOR_SEC:
            if transition_cfg.fade_micro_crossfade_sec > MIN_CLICK_FADE_SEC:
                trailing_profile = curr.silence or SilenceProfile()
                leading_profile = next_seg.silence or SilenceProfile()

                fade_out_allowance = 0.0
                fade_in_allowance = 0.0
                if transition_cfg.mode == "smart" and smart_decisions:
                    prev_decision = smart_decisions.get(i) or {}
                    next_decision = smart_decisions.get(i + 1) or {}
                    fade_out_allowance = float(prev_decision.get("fade_out_allowance", 0.0) or 0.0)
                    fade_in_allowance = float(next_decision.get("fade_in_allowance", 0.0) or 0.0)

                effective_trailing = max(
                    trailing_profile.trailing_seconds - FADE_PROFILE_GUARD_SEC + fade_out_allowance,
                    0.0,
                )
                effective_leading = max(
                    leading_profile.leading_seconds - FADE_PROFILE_GUARD_SEC + fade_in_allowance,
                    0.0,
                )
                available = max(effective_trailing + effective_leading, 0.0)

                if available > MIN_CLICK_FADE_SEC:
                    fallback_overlap = min(
                        max(
                            transition_cfg.fade_micro_crossfade_sec,
                            SMART_MIN_FALLBACK_OVERLAP_SEC,
                        ),
                        curr.duration * transition_cfg.min_clip_ratio,
                        next_seg.duration * transition_cfg.min_clip_ratio,
                        transition_cfg.crossfade_sec,
                        available,
                    )
                    if fallback_overlap <= MIN_CLICK_FADE_SEC:
                        fallback_overlap = None

            if fallback_overlap is None:
                continue
            overlap_seconds = fallback_overlap
            should_crossfade = True

        overlap = min(
            overlap_seconds,
            curr.duration * transition_cfg.min_clip_ratio,
            next_seg.duration * transition_cfg.min_clip_ratio,
        )

        if overlap <= MIN_FADE_FLOOR_SEC:
            continue

        prev_overlaps[i + 1] = overlap
        next_overlaps[i] = overlap

        if decision is not None:
            decision["applied_overlap"] = overlap
            if fallback_overlap is not None:
                decision["fallback_overlap"] = fallback_overlap

        start_time = max(segment_starts[i + 1] - overlap, 0.0)
        overlays.append(CrossfadeOverlay(segment_index=i + 1, overlap=overlap, start_time=start_time))

    return CrossfadePlan(overlays, audio_sequence, prev_overlaps, next_overlaps)


def concat_tracks(
    segments: List[SegmentNode],
    audio_labels: List[str],
) -> Tuple[List[str], str, str]:
    concat_filters: List[str] = []

    video_inputs = "".join(f"[{s.video_label}]" for s in segments)
    concat_filters.append(f"{video_inputs}concat=n={len(segments)}:v=1:a=0[outv]")

    audio_output_label = "base_a"
    if not audio_labels:
        concat_filters.append("anullsrc=r=48000:cl=mono[base_a]")
        return concat_filters, "outv", audio_output_label

    if len(audio_labels) == 1:
        concat_filters.append(f"[{audio_labels[0]}]anull[{audio_output_label}]")
        return concat_filters, "outv", audio_output_label

    audio_inputs = "".join(f"[{label}]" for label in audio_labels)
    concat_filters.append(
        f"{audio_inputs}concat=n={len(audio_labels)}:v=0:a=1[{audio_output_label}]"
    )
    return concat_filters, "outv", audio_output_label


def measure_segment_loudness(
    ffmpeg_bin: str,
    video_path: Path,
    start: float,
    end: float,
) -> Optional[float]:
    try:
        cmd = [
            ffmpeg_bin,
            "-i",
            str(video_path),
            "-ss",
            str(start),
            "-to",
            str(end),
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )

        for line in result.stderr.splitlines():
            if "Integrated loudness" in line and "LUFS" in line:
                try:
                    parts = line.split("Integrated loudness:")[-1].split("LUFS")[0]
                    return float(parts.strip())
                except (IndexError, ValueError):
                    continue
            if "I:" in line and "LUFS" in line:
                try:
                    lufs_str = line.split("I:")[1].split("LUFS")[0].strip()
                    return float(lufs_str)
                except (IndexError, ValueError):
                    continue
    except Exception as exc:  # pragma: no cover - defensive logging only
        LOGGER.debug("Loudness measurement failed (%s-%s): %s", start, end, exc)
    return None


def apply_loudness_matching(
    ffmpeg_bin: str,
    segments: List[SegmentNode],
    video_path: Path,
    transition_cfg: TransitionConfig,
    cache: LoudnessCache,
) -> None:
    if not transition_cfg.loudness_match or len(segments) <= 1:
        return

    for seg in segments:
        cache_key = f"{seg.start:.3f}-{seg.end:.3f}"
        cached_value = cache.get(cache_key)
        if cached_value is not None:
            seg.loudness_lufs = cached_value
            continue

        seg.loudness_lufs = measure_segment_loudness(
            ffmpeg_bin,
            video_path,
            seg.start,
            seg.end,
        )
        if seg.loudness_lufs is not None:
            cache.set(cache_key, seg.loudness_lufs)

    valid_loudness = [s.loudness_lufs for s in segments if s.loudness_lufs is not None]
    if len(valid_loudness) < 2:
        cache.flush()
        return

    target_lufs = sum(valid_loudness) / len(valid_loudness)

    for seg in segments:
        if seg.loudness_lufs is not None:
            gain = target_lufs - seg.loudness_lufs
            seg.gain_db = max(-6.0, min(6.0, gain))

    cache.flush()


__all__ = [
    "TransitionConfig",
    "SegmentNode",
    "SilenceProfile",
    "CrossfadeOverlay",
    "CrossfadePlan",
    "LoudnessCache",
    "FADE_PROFILE_GUARD_SEC",
    "MIN_CLICK_FADE_SEC",
    "build_segment_nodes",
    "build_audio_fades",
    "get_ffmpeg_curve",
    "inspect_segment_edges",
    "collect_silence_profiles",
    "detect_silence_boundaries",
    "smart_transition_decision",
    "build_crossfade_chain",
    "concat_tracks",
    "measure_segment_loudness",
    "apply_loudness_matching",
]
