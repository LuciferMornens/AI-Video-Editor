from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple


LOGGER = logging.getLogger(__name__)

# Tunable constants shared across audio transition helpers.
EDGE_TOUCH_TOLERANCE_SEC = 0.01
DEFAULT_ANALYSIS_WINDOW_SEC = 0.35
MIN_ANALYSIS_WINDOW_SEC = 0.25
SILENCE_THRESHOLD_DB = -40.0
MIN_SILENCE_RUN_SEC = 0.05
MIN_OVERLAP_SEC = 0.06
SILENCE_OVERLAP_PAD_SEC = 0.04
MIN_FADE_FLOOR_SEC = 0.03
MIN_EDGE_SILENCE_FOR_OVERLAY_SEC = 0.05


@dataclass
class SilenceProfile:
    """Measured silence around a segment's edges in seconds."""

    leading_seconds: float = 0.0
    trailing_seconds: float = 0.0
    has_leading: bool = False
    has_trailing: bool = False


def _safe_float_from_line(line: str, marker: str) -> Optional[float]:
    if marker not in line:
        return None
    try:
        fragment = line.split(marker, 1)[1]
    except IndexError:
        return None
    fragment = fragment.split("|", 1)[0]
    token = fragment.strip().split()[0]
    try:
        return float(token)
    except ValueError:
        return None


def _parse_silence_intervals(stderr: str, window_len: float) -> List[Tuple[float, float]]:
    intervals: List[Tuple[float, float]] = []
    current_start: Optional[float] = None
    for raw_line in stderr.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "silence_start" in line:
            value = _safe_float_from_line(line, "silence_start:")
            if value is None:
                continue
            current_start = max(0.0, min(value, window_len))
        elif "silence_end" in line and current_start is not None:
            value = _safe_float_from_line(line, "silence_end:")
            if value is None:
                continue
            end_value = max(0.0, min(value, window_len))
            end_clamped = max(current_start, end_value)
            intervals.append((current_start, end_clamped))
            current_start = None
    if current_start is not None:
        intervals.append((current_start, window_len))
    return intervals


def inspect_segment_edges(
    ffmpeg_bin: str,
    video_path: Path,
    segment: Any,
    analysis_window: float = DEFAULT_ANALYSIS_WINDOW_SEC,
    silence_threshold_db: float = SILENCE_THRESHOLD_DB,
    min_silence_sec: float = MIN_SILENCE_RUN_SEC,
) -> SilenceProfile:
    """Measure silence around a segment's leading and trailing edges."""

    try:
        start = float(getattr(segment, "start"))
        end = float(getattr(segment, "end"))
    except (AttributeError, TypeError, ValueError) as exc:  # pragma: no cover - defensive logging only
        LOGGER.debug("Segment missing start/end metadata: %s", exc)
        return SilenceProfile()

    duration = float(getattr(segment, "duration", end - start))
    idx = getattr(segment, "idx", -1)

    if duration <= 0:
        return SilenceProfile()

    window = max(MIN_ANALYSIS_WINDOW_SEC, analysis_window)
    leading_window = min(window, duration)
    trailing_window = min(window, duration)

    leading_silence = 0.0
    trailing_silence = 0.0

    try:
        if leading_window > 0:
            cmd_start = [
                ffmpeg_bin,
                "-hide_banner",
                "-nostats",
                "-loglevel",
                "error",
                "-ss",
                f"{start:.3f}",
                "-t",
                f"{leading_window:.3f}",
                "-i",
                str(video_path),
                "-vn",
                "-sn",
                "-dn",
                "-af",
                f"silencedetect=n={silence_threshold_db}dB:d={min_silence_sec}",
                "-f",
                "null",
                "-",
            ]
            result_start = subprocess.run(
                cmd_start,
                capture_output=True,
                text=True,
                check=False,
            )
            intervals = _parse_silence_intervals(result_start.stderr, leading_window)
            for interval_start, interval_end in intervals:
                if interval_start <= EDGE_TOUCH_TOLERANCE_SEC:
                    leading_silence = max(0.0, min(interval_end, leading_window) - interval_start)
                    break
    except Exception as exc:  # pragma: no cover - defensive logging only
        LOGGER.debug("Failed to probe leading silence for segment %s: %s", idx, exc)

    try:
        if trailing_window > 0:
            tail_start = max(end - trailing_window, start)
            cmd_end = [
                ffmpeg_bin,
                "-hide_banner",
                "-nostats",
                "-loglevel",
                "error",
                "-ss",
                f"{tail_start:.3f}",
                "-t",
                f"{trailing_window:.3f}",
                "-i",
                str(video_path),
                "-vn",
                "-sn",
                "-dn",
                "-af",
                f"silencedetect=n={silence_threshold_db}dB:d={min_silence_sec}",
                "-f",
                "null",
                "-",
            ]
            result_end = subprocess.run(
                cmd_end,
                capture_output=True,
                text=True,
                check=False,
            )
            intervals = _parse_silence_intervals(result_end.stderr, trailing_window)
            for interval_start, interval_end in reversed(intervals):
                if interval_end >= trailing_window - EDGE_TOUCH_TOLERANCE_SEC:
                    trailing_silence = max(0.0, trailing_window - max(0.0, interval_start))
                    break
    except Exception as exc:  # pragma: no cover - defensive logging only
        LOGGER.debug("Failed to probe trailing silence for segment %s: %s", idx, exc)

    return SilenceProfile(
        leading_seconds=leading_silence,
        trailing_seconds=trailing_silence,
        has_leading=leading_silence >= max(min_silence_sec - 1e-3, 0.0),
        has_trailing=trailing_silence >= max(min_silence_sec - 1e-3, 0.0),
    )


def collect_silence_profiles(
    ffmpeg_bin: str,
    video_path: Path,
    segments: Sequence[Any],
    analysis_window: float = DEFAULT_ANALYSIS_WINDOW_SEC,
    silence_threshold_db: float = SILENCE_THRESHOLD_DB,
    min_silence_sec: float = MIN_SILENCE_RUN_SEC,
) -> List[SilenceProfile]:
    profiles: List[SilenceProfile] = []
    for seg in segments:
        profile = inspect_segment_edges(
            ffmpeg_bin,
            video_path,
            seg,
            analysis_window=analysis_window,
            silence_threshold_db=silence_threshold_db,
            min_silence_sec=min_silence_sec,
        )
        if hasattr(seg, "silence"):
            setattr(seg, "silence", profile)
        profiles.append(profile)
    return profiles


__all__ = [
    "SilenceProfile",
    "collect_silence_profiles",
    "inspect_segment_edges",
    "DEFAULT_ANALYSIS_WINDOW_SEC",
    "MIN_ANALYSIS_WINDOW_SEC",
    "MIN_SILENCE_RUN_SEC",
    "MIN_OVERLAP_SEC",
    "SILENCE_OVERLAP_PAD_SEC",
    "MIN_FADE_FLOOR_SEC",
    "MIN_EDGE_SILENCE_FOR_OVERLAY_SEC",
]
