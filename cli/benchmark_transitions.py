from __future__ import annotations

import json
import time
from pathlib import Path

import click

from gling_local.media import render_video_with_cuts


FFMPEG_BIN = "ffmpeg"


def _ensure_fixture(video_path: Path, duration: int) -> None:
    if video_path.exists():
        return
    cmd = [
        FFMPEG_BIN,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=gray:s=640x360:r=30:d={duration}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=523:duration={duration}",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "30",
        str(video_path),
    ]
    click.echo(f"Generating synthetic fixture: {video_path}")
    click.echo(" ".join(cmd))
    from subprocess import run

    run(cmd, check=True)


def _build_uniform_segments(duration: int, segment_length: float) -> list[tuple[float, float]]:
    keep = []
    start = 0.0
    while start < duration:
        end = min(start + segment_length, float(duration))
        keep.append((start, end))
        start = end
    return keep


@click.command()
@click.option("--video", type=click.Path(path_type=Path), default=Path("benchmark_fixture.mp4"))
@click.option("--duration", default=600, show_default=True, help="Fixture duration in seconds.")
@click.option("--segment", "segment_length", default=6.0, show_default=True, help="Segment length in seconds.")
@click.option("--output", "output_dir", type=click.Path(path_type=Path), default=Path("benchmarks"))
def main(
    video: Path,
    duration: int,
    segment_length: float,
    output_dir: Path,
) -> None:
    _ensure_fixture(video, duration)
    keep_segments = _build_uniform_segments(duration, segment_length)

    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for mode in ("fade", "crossfade"):
        target = output_dir / f"benchmark_{mode}.mp4"
        start = time.perf_counter()
        render_video_with_cuts(
            video,
            keep_segments,
            target,
            transition_mode=mode,
            audio_loudness_match=False,
        )
        elapsed = time.perf_counter() - start
        results[mode] = {
            "seconds": elapsed,
            "output": str(target),
        }

    baseline = results["fade"]["seconds"]
    cross_time = results["crossfade"]["seconds"]
    results["delta_percent"] = (cross_time - baseline) / baseline if baseline else 0.0

    report_path = output_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(results, indent=2))
    click.echo(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

