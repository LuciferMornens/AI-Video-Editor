from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .audio_transitions import (
    LoudnessCache,
    TransitionConfig,
    apply_loudness_matching,
    build_audio_fades,
    build_crossfade_chain,
    build_segment_nodes,
    collect_silence_profiles,
    concat_tracks,
    get_ffmpeg_curve,
    MIN_CLICK_FADE_SEC,
    smart_transition_decision,
    SilenceProfile,
)
from .types import CutSpan


LOGGER = logging.getLogger(__name__)

FFMPEG_BIN = "ffmpeg"

BREATH_PADDING_SEC = 0.1
"""Extra audio (seconds) preserved around cut boundaries to avoid abrupt pacing."""

WORD_GUARD_SEC = 0.05
"""Minimum safety window kept around transcript word boundaries."""


def extract_audio(
    video_path: Path,
    target_dir: Path,
    *,
    sample_rate: int = 32000,
    channels: int = 1,
    sample_format: str = "pcm_s16le",
) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{sample_rate}hz"
    audio_path = target_dir / f"{video_path.stem}_{suffix}.wav"
    cmd = [
        FFMPEG_BIN,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        sample_format,
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(audio_path),
    ]
    subprocess.run(cmd, check=True)
    return audio_path


def normalize_cuts(cuts: Iterable[CutSpan], total_duration: float) -> List[CutSpan]:
    merged: List[CutSpan] = []
    for cut in sorted(cuts, key=lambda c: c.start):
        start = max(0.0, min(cut.start, total_duration))
        end = max(0.0, min(cut.end, total_duration))
        if end <= start:
            continue
        if merged and start <= merged[-1].end + 1e-3 and cut.reason == merged[-1].reason:
            merged[-1].end = max(merged[-1].end, end)
            merged[-1].confidence = max(merged[-1].confidence, cut.confidence)
        else:
            merged.append(CutSpan(start=start, end=end, reason=cut.reason, confidence=cut.confidence))
    return merged


def compute_keep_segments(
    cuts: Iterable[CutSpan],
    duration: float,
    min_duration: float = 0.05,
    breath_padding_sec: float = BREATH_PADDING_SEC,
    breath_max_cut_sec: Optional[float] = None,
    word_boundaries: Optional[Sequence[Tuple[float, float]]] = None,
    word_guard_sec: float = WORD_GUARD_SEC,
) -> List[tuple[float, float]]:
    keep: List[tuple[float, float]] = []
    cursor = 0.0
    for cut in normalize_cuts(cuts, duration):
        left_shrink = 0.0
        right_shrink = 0.0
        if (
            cut.duration > 0.0
            and breath_padding_sec > 0.0
            and (breath_max_cut_sec is None or cut.duration <= breath_max_cut_sec)
        ):
            left_shrink = min(breath_padding_sec, cut.duration / 2.0)
            right_shrink = min(breath_padding_sec, cut.duration - left_shrink)

        adjusted_start = min(max(cut.start + left_shrink, cursor), cut.end)
        adjusted_end = max(min(cut.end - right_shrink, duration), adjusted_start)

        if word_boundaries and word_guard_sec > 0.0:
            prev_end_candidates = [end for _, end in word_boundaries if end <= adjusted_start + 1e-3]
            next_start_candidates = [start for start, _ in word_boundaries if start >= adjusted_end - 1e-3]

            if prev_end_candidates:
                prev_end = max(prev_end_candidates)
                min_start = prev_end + word_guard_sec
                if min_start < adjusted_end:
                    adjusted_start = max(adjusted_start, min_start)
            if next_start_candidates:
                next_start = min(next_start_candidates)
                max_end = next_start - word_guard_sec
                if max_end > adjusted_start:
                    adjusted_end = min(adjusted_end, max_end)

            if next_start_candidates and prev_end_candidates and adjusted_end <= adjusted_start:
                prev_end = max(prev_end_candidates)
                next_start = min(next_start_candidates)
                span = max(next_start - prev_end, 0.0)
                if span > 2e-3:
                    guard = max(min(word_guard_sec, span / 2 - 1e-3), 0.0)
                    adjusted_start = max(cut.start, prev_end + guard)
                    adjusted_end = min(cut.end, next_start - guard)
                else:
                    adjusted_start = cut.start
                    adjusted_end = cut.end

        adjusted_start = max(min(adjusted_start, duration), cursor)
        adjusted_end = max(min(adjusted_end, duration), adjusted_start)

        if adjusted_start - cursor >= min_duration:
            keep.append((cursor, adjusted_start))
        cursor = max(cursor, adjusted_end)
    if duration - cursor >= min_duration:
        keep.append((cursor, duration))
    return keep


def render_video_with_cuts(
    video_path: Path,
    keep_segments: List[tuple[float, float]],
    output_path: Path,
    codec: str = "libx264",
    audio_codec: str = "aac",
    crf: int = 14,
    preset: str = "slow",
    audio_bitrate: str | None = "192k",
    pix_fmt: str | None = "yuv420p",
    transition_mode: str = "fade",
    audio_fade_default_sec: float = 0.12,
    audio_crossfade_sec: float = 0.18,
    audio_transition_min_clip_ratio: float = 0.2,
    audio_loudness_match: bool = False,
    audio_transition_curve: str = "sine",
    audio_fade_fallback_sec: float = 0.06,
    audio_fade_micro_crossfade_sec: float = 0.05,
    audio_loudness_normalize: bool = False,
    audio_loudness_target: float = -16.0,
    audio_loudness_lra: float = 7.0,
    audio_loudness_true_peak: float = -1.5,
    transition_debug: Optional[List[Dict[str, object]]] = None,
) -> Path:
    if not keep_segments:
        raise ValueError("keep_segments is empty; refusing to render an empty video")

    transition_cfg = TransitionConfig(
        mode=transition_mode,
        fade_default_sec=audio_fade_default_sec,
        crossfade_sec=audio_crossfade_sec,
        min_clip_ratio=audio_transition_min_clip_ratio,
        loudness_match=audio_loudness_match,
        curve=audio_transition_curve,
        fade_fallback_sec=audio_fade_fallback_sec,
        fade_micro_crossfade_sec=audio_fade_micro_crossfade_sec,
    )

    segments = build_segment_nodes(keep_segments)

    silence_profiles = collect_silence_profiles(FFMPEG_BIN, video_path, segments)

    cache_path = output_path.parent / f"{video_path.stem}_loudness.json"
    loudness_cache = LoudnessCache(cache_path if transition_cfg.loudness_match else None)
    apply_loudness_matching(FFMPEG_BIN, segments, video_path, transition_cfg, loudness_cache)

    filter_parts: List[str] = []

    smart_decisions: Optional[Dict[int, Dict[str, object]]] = None
    if transition_cfg.mode == "smart":
        smart_decisions = smart_transition_decision(
            FFMPEG_BIN,
            segments,
            video_path,
            transition_cfg,
            silence_profiles=silence_profiles,
        )

    crossfade_plan = build_crossfade_chain(segments, transition_cfg, smart_decisions)

    overlay_sources: Dict[int, Optional[str]] = {i: None for i in range(len(segments))}
    base_audio_labels: List[str] = []

    overlay_lookup: Dict[int, Dict[str, float]] = {
        overlay.segment_index: {
            "overlap": overlay.overlap,
            "start_time": overlay.start_time,
        }
        for overlay in crossfade_plan.overlays
    }

    for i, seg in enumerate(segments):
        is_first = i == 0
        is_last = i == len(segments) - 1
        prev_overlap = crossfade_plan.prev_overlaps[i]
        next_overlap = crossfade_plan.next_overlaps[i]

        filter_parts.append(
            f"[0:v]trim=start={seg.start:.3f}:end={seg.end:.3f},setpts=PTS-STARTPTS[{seg.video_label}]"
        )

        audio_filter = (
            f"[0:a]atrim=start={seg.start:.3f}:end={seg.end:.3f},asetpts=PTS-STARTPTS"
        )

        if seg.gain_db != 0.0:
            audio_filter += f",volume={seg.gain_db:.2f}dB"

        raw_label = f"{seg.audio_label}_raw"
        filter_parts.append(f"{audio_filter}[{raw_label}]")

        base_source_label = raw_label
        overlay_sources[i] = None
        if crossfade_plan.prev_overlaps[i] is not None:
            base_source_label = f"{seg.audio_label}_prefade"
            overlay_label = f"{seg.audio_label}_overlay"
            filter_parts.append(
                f"[{raw_label}]asplit=2[{base_source_label}][{overlay_label}]"
            )
            overlay_sources[i] = overlay_label

        fade_in, fade_out = build_audio_fades(
            seg,
            transition_cfg,
            is_first,
            is_last,
            prev_overlap=prev_overlap,
            next_overlap=next_overlap,
            smart_decision=smart_decisions.get(i) if smart_decisions else None,
        )

        base_filters = []
        if fade_in > 0:
            curve = get_ffmpeg_curve(transition_cfg.curve)
            base_filters.append(f"afade=t=in:d={fade_in:.3f}:curve={curve}")
        if fade_out > 0:
            curve = get_ffmpeg_curve(transition_cfg.curve)
            fade_start = max(seg.duration - fade_out, 0.0)
            base_filters.append(
                f"afade=t=out:st={fade_start:.3f}:d={fade_out:.3f}:curve={curve}"
            )

        base_label = f"{seg.audio_label}_base"
        if base_filters:
            filter_parts.append(
                f"[{base_source_label}]{','.join(base_filters)}[{base_label}]"
            )
        else:
            filter_parts.append(f"[{base_source_label}]anull[{base_label}]")

        base_audio_labels.append(base_label)

        if transition_debug is not None:
            profile = seg.silence or SilenceProfile()
            record: Dict[str, object] = {
                "mode": transition_cfg.mode,
                "index": seg.idx,
                "start": seg.start,
                "end": seg.end,
                "duration": seg.duration,
                "fade_in": fade_in,
                "fade_out": fade_out,
                "prev_overlap": prev_overlap,
                "next_overlap": next_overlap,
                "gain_db": seg.gain_db,
                "silence": {
                    "leading_seconds": profile.leading_seconds,
                    "trailing_seconds": profile.trailing_seconds,
                    "has_leading": profile.has_leading,
                    "has_trailing": profile.has_trailing,
                },
                "overlay_source": overlay_lookup.get(i),
            }
            if smart_decisions:
                record["smart_decision"] = smart_decisions.get(i)
            transition_debug.append(record)

    concat_filters, video_output_label, base_audio_label = concat_tracks(segments, base_audio_labels)
    filter_parts.extend(concat_filters)

    overlay_labels: List[str] = []
    for idx, overlay in enumerate(crossfade_plan.overlays):
        source_label = overlay_sources.get(overlay.segment_index)
        if not source_label:
            continue
        trim_label = f"ov{idx}_trim"
        filter_parts.append(
            f"[{source_label}]atrim=start=0:end={overlay.overlap:.3f},asetpts=PTS-STARTPTS[{trim_label}]"
        )
        curve = get_ffmpeg_curve(transition_cfg.curve)
        fade_label = f"{trim_label}_fade"
        fade_in_d = max(min(overlay.overlap / 2.0, overlay.overlap), MIN_CLICK_FADE_SEC)
        fade_out_start = max(overlay.overlap - fade_in_d, 0.0)

        fade_mid_label = f"{trim_label}_fadein"
        filter_parts.append(
            f"[{trim_label}]afade=t=in:d={fade_in_d:.3f}:curve={curve}[{fade_mid_label}]"
        )
        filter_parts.append(
            f"[{fade_mid_label}]afade=t=out:st={fade_out_start:.3f}:d={fade_in_d:.3f}:curve={curve}[{fade_label}]"
        )
        delay_ms = max(int(round(overlay.start_time * 1000)), 0)
        overlay_label = f"ov{idx}"
        filter_parts.append(
            f"[{fade_label}]adelay={delay_ms}:all=1[{overlay_label}]"
        )
        overlay_labels.append(overlay_label)

    output_audio_label = "outa"
    if overlay_labels:
        mix_inputs = "".join([f"[{base_audio_label}]"] + [f"[{lbl}]" for lbl in overlay_labels])
        filter_parts.append(
            f"{mix_inputs}amix=inputs={1 + len(overlay_labels)}:normalize=0[{output_audio_label}]"
        )
    else:
        filter_parts.append(f"[{base_audio_label}]anull[{output_audio_label}]")

    if audio_loudness_normalize:
        normalized_label = f"{output_audio_label}_norm"
        loudnorm_filter = (
            f"[{output_audio_label}]loudnorm="
            f"I={audio_loudness_target:.1f}:"
            f"LRA={max(audio_loudness_lra, 0.1):.1f}:"
            f"TP={audio_loudness_true_peak:.1f}:"
            "print_format=summary"
        )
        filter_parts.append(f"{loudnorm_filter}[{normalized_label}]")
        output_audio_label = normalized_label

    filter_complex = ";".join(filter_parts)
    LOGGER.debug("FFmpeg filter graph: %s", filter_complex)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        FFMPEG_BIN,
        "-y",
        "-i",
        str(video_path),
        "-filter_complex",
        filter_complex,
        "-map",
        f"[{video_output_label}]",
        "-map",
        f"[{output_audio_label}]",
        "-c:v",
        codec,
        "-crf",
        str(crf),
        "-preset",
        preset,
        "-c:a",
        audio_codec,
    ]
    if audio_bitrate:
        cmd.extend(["-b:a", audio_bitrate])
    if pix_fmt:
        cmd.extend(["-pix_fmt", pix_fmt])
    cmd.append(str(output_path))
    subprocess.run(cmd, check=True)
    return output_path


def measure_audio_loudness(video_path: Path) -> Dict[str, float]:
    cmd = [
        FFMPEG_BIN,
        "-i",
        str(video_path),
        "-vn",
        "-af",
        "ebur128=peak=true",
        "-f",
        "null",
        "-",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    integrated = None
    lra = None
    true_peak = None
    for line in result.stderr.splitlines():
        if "Integrated loudness" in line and "LUFS" in line:
            try:
                value = line.split("Integrated loudness:")[-1].split("LUFS")[0].strip()
                integrated = float(value)
            except (IndexError, ValueError):
                pass
        elif "I:" in line and "LUFS" in line:
            tokens = line.split()
            for idx, token in enumerate(tokens):
                if token.startswith("I:") and idx + 1 < len(tokens):
                    candidate = tokens[idx + 1]
                    candidate = candidate.replace("LUFS", "")
                    try:
                        integrated = float(candidate)
                    except ValueError:
                        continue
        if "Loudness range" in line and "LU" in line:
            try:
                value = line.split("Loudness range:")[-1].split("LU")[0].strip()
                lra = float(value)
            except (IndexError, ValueError):
                pass
        elif "LRA:" in line and "LU" in line:
            tokens = line.split()
            for idx, token in enumerate(tokens):
                if token.startswith("LRA:") and idx + 1 < len(tokens):
                    candidate = tokens[idx + 1]
                    candidate = candidate.replace("LU", "")
                    try:
                        lra = float(candidate)
                    except ValueError:
                        continue
        if "True peak" in line and "dBFS" in line:
            try:
                value = line.split("True peak:")[-1].split("dBFS")[0].strip()
                true_peak = float(value)
            except (IndexError, ValueError):
                pass
        elif "Peak:" in line and "dBFS" in line:
            tokens = line.split()
            for idx, token in enumerate(tokens):
                if token.startswith("Peak:") and idx + 1 < len(tokens):
                    candidate = tokens[idx + 1]
                    candidate = candidate.replace("dBFS", "")
                    try:
                        true_peak = float(candidate)
                    except ValueError:
                        continue
    return {
        "integrated_lufs": integrated if integrated is not None else float("nan"),
        "lra": lra if lra is not None else float("nan"),
        "true_peak_dbfs": true_peak if true_peak is not None else float("nan"),
        "ffmpeg_exit_code": result.returncode,
    }


def export_cut_list(cuts: Iterable[CutSpan], target_path: Path) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    data = [asdict(cut) for cut in cuts]
    target_path.write_text(json.dumps(data, indent=2))
    return target_path


__all__ = [
    "extract_audio",
    "normalize_cuts",
    "compute_keep_segments",
    "render_video_with_cuts",
    "export_cut_list",
    "measure_audio_loudness",
    "TransitionConfig",
]
