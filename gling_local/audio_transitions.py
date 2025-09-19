from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


LOGGER = logging.getLogger(__name__)


@dataclass
class TransitionConfig:
    """Audio transition configuration shared across render paths."""

    mode: str = "fade"
    fade_default_sec: float = 0.12
    crossfade_sec: float = 0.18
    min_clip_ratio: float = 0.2
    loudness_match: bool = False
    curve: str = "sine"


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


def build_audio_fades(
    segment: SegmentNode,
    transition_cfg: TransitionConfig,
    is_first: bool,
    is_last: bool,
    prev_overlap: Optional[float] = None,
    next_overlap: Optional[float] = None,
) -> Tuple[float, float]:
    fade_in = 0.0
    fade_out = 0.0

    max_fade = segment.duration * transition_cfg.min_clip_ratio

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
    has_silence_start = False
    has_silence_end = False

    try:
        check_start = min(segment.start + threshold_sec, segment.end)
        cmd_start = [
            ffmpeg_bin,
            "-i",
            str(video_path),
            "-ss",
            str(segment.start),
            "-to",
            str(check_start),
            "-af",
            "silencedetect=n=-40dB:d=0.05",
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
        if "silence_start" in result_start.stderr:
            has_silence_start = True

        check_end = max(segment.end - threshold_sec, segment.start)
        cmd_end = [
            ffmpeg_bin,
            "-i",
            str(video_path),
            "-ss",
            str(check_end),
            "-to",
            str(segment.end),
            "-af",
            "silencedetect=n=-40dB:d=0.05",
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
        if "silence_end" in result_end.stderr:
            has_silence_end = True
        elif "silence_start" in result_end.stderr:
            # silencedetect omits silence_end when the clip terminates in silence;
            # seeing silence_start in the tail window is still evidence of trailing silence.
            has_silence_end = True
    except Exception as exc:  # pragma: no cover - defensive logging only
        LOGGER.debug("Silence detection failed for segment %s: %s", segment.idx, exc)

    return has_silence_start, has_silence_end


def smart_transition_decision(
    ffmpeg_bin: str,
    segments: List[SegmentNode],
    video_path: Path,
    transition_cfg: TransitionConfig,
    silence_threshold_sec: float = 0.1,
) -> Dict[int, Dict[str, object]]:
    decisions: Dict[int, Dict[str, object]] = {}

    for i, seg in enumerate(segments):
        has_silence_start, has_silence_end = detect_silence_boundaries(
            ffmpeg_bin,
            video_path,
            seg,
            silence_threshold_sec,
        )

        if i > 0:
            prev_seg = segments[i - 1]
            _, prev_has_silence_end = detect_silence_boundaries(
                ffmpeg_bin,
                video_path,
                prev_seg,
                silence_threshold_sec,
            )

            if prev_has_silence_end or has_silence_start:
                use_crossfade = False
                overlap_ratio = 0.25
            else:
                use_crossfade = True
                overlap_ratio = 1.0
        else:
            use_crossfade = False
            overlap_ratio = 1.0

        decisions[i] = {
            "use_crossfade": use_crossfade,
            "overlap_ratio": overlap_ratio,
            "has_silence_start": has_silence_start,
            "has_silence_end": has_silence_end,
        }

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

    if len(segments) == 1 or transition_cfg.mode == "fade":
        return CrossfadePlan(overlays, audio_sequence, prev_overlaps, next_overlaps)

    smart_decisions = smart_decisions or {}

    timeline_start = 0.0
    segment_starts: List[float] = []
    for seg in segments:
        segment_starts.append(timeline_start)
        timeline_start += seg.duration

    for i in range(len(segments) - 1):
        curr = segments[i]
        next_seg = segments[i + 1]

        decision = smart_decisions.get(i + 1, {})
        should_crossfade = transition_cfg.mode == "crossfade" or decision.get("use_crossfade", False)
        overlap_ratio = decision.get("overlap_ratio", 1.0)

        overlap = min(
            transition_cfg.crossfade_sec * overlap_ratio,
            curr.duration * transition_cfg.min_clip_ratio,
            next_seg.duration * transition_cfg.min_clip_ratio,
        )

        if not should_crossfade or overlap <= 0.01:
            continue

        prev_overlaps[i + 1] = overlap
        next_overlaps[i] = overlap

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
    "CrossfadeOverlay",
    "CrossfadePlan",
    "LoudnessCache",
    "build_segment_nodes",
    "build_audio_fades",
    "get_ffmpeg_curve",
    "detect_silence_boundaries",
    "smart_transition_decision",
    "build_crossfade_chain",
    "concat_tracks",
    "measure_segment_loudness",
    "apply_loudness_matching",
]
