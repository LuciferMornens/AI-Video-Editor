from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, List

from .types import CutSpan

FFMPEG_BIN = "ffmpeg"
AUDIO_FADE_SEC = 0.05


def extract_audio(video_path: Path, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    audio_path = target_dir / f"{video_path.stem}_16khz.wav"
    cmd = [
        FFMPEG_BIN,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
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


def compute_keep_segments(cuts: Iterable[CutSpan], duration: float, min_duration: float = 0.05) -> List[tuple[float, float]]:
    keep: List[tuple[float, float]] = []
    cursor = 0.0
    for cut in normalize_cuts(cuts, duration):
        if cut.start - cursor >= min_duration:
            keep.append((cursor, cut.start))
        cursor = max(cursor, cut.end)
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
) -> Path:
    if not keep_segments:
        raise ValueError("keep_segments is empty; refusing to render an empty video")

    filter_parts: List[str] = []
    concat_inputs: List[str] = []
    for idx, (start, end) in enumerate(keep_segments):
        duration = max(0.0, end - start)
        fade = min(AUDIO_FADE_SEC, max(duration / 2 - 1e-3, 0.0))
        filter_parts.append(
            f"[0:v]trim=start={start:.3f}:end={end:.3f},setpts=PTS-STARTPTS[v{idx}]"
        )
        audio_trim = (
            f"[0:a]atrim=start={start:.3f}:end={end:.3f},asetpts=PTS-STARTPTS"
        )
        if fade > 0:
            audio_trim += (
                f",afade=t=in:d={fade:.3f},afade=t=out:st={max(duration - fade, 0.0):.3f}:d={fade:.3f}"
            )
        filter_parts.append(f"{audio_trim}[a{idx}]")
        concat_inputs.append(f"[v{idx}][a{idx}]")

    filter_parts.append(
        "".join(concat_inputs)
        + f"concat=n={len(keep_segments)}:v=1:a=1[outv][outa]"
    )
    filter_complex = ";".join(filter_parts)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        FFMPEG_BIN,
        "-y",
        "-i",
        str(video_path),
        "-filter_complex",
        filter_complex,
        "-map",
        "[outv]",
        "-map",
        "[outa]",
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
]
