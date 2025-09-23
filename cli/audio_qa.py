from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import click

from gling_local.media import render_video_with_cuts
from gling_local.transition_plan import (
    HEAD_WINDOW_SEC,
    TAIL_WINDOW_SEC,
    enrich_transition_debug,
    load_transcript_words,
)


def _load_keep_segments(metadata_path: Path | None, keep_path: Path | None) -> List[Tuple[float, float]]:
    if keep_path:
        data = json.loads(keep_path.read_text())
        return [(float(start), float(end)) for start, end in data]

    if metadata_path:
        data = json.loads(metadata_path.read_text())
        keep_segments = data.get("keep_segments")
        if keep_segments is None:
            raise click.UsageError("metadata file missing 'keep_segments' key")
        return [(float(start), float(end)) for start, end in keep_segments]

    raise click.UsageError("Provide either --keep or --metadata path")


@click.command()
@click.argument("video", type=click.Path(exists=True, path_type=Path))
@click.option("--metadata", type=click.Path(exists=True, path_type=Path), help="Pipeline metadata JSON containing 'keep_segments'.")
@click.option("--keep", type=click.Path(exists=True, path_type=Path), help="JSON array of [start, end] keep segments.")
@click.option(
    "--mode",
    "modes",
    multiple=True,
    default=("fade", "crossfade", "smart"),
    help="Transition modes to render for A/B comparison.",
)
@click.option("--out", "out_dir", type=click.Path(path_type=Path), default=None, help="Directory for QA outputs (defaults to <video>/../qa_outputs).")
@click.option("--loudness-match/--no-loudness-match", default=True, show_default=True)
@click.option("--fade", "fade_sec", default=0.12, show_default=True, help="Base fade length in seconds.")
@click.option("--crossfade", "crossfade_sec", default=0.18, show_default=True, help="Crossfade duration in seconds.")
@click.option("--curve", "curve", default="sine", show_default=True, type=click.Choice(["linear", "sine", "log"]))
@click.option(
    "--dump-plan/--no-dump-plan",
    default=True,
    show_default=True,
    help="Write transition diagnostics to transition_plan.json inside the output directory.",
)
def main(
    video: Path,
    metadata: Path | None,
    keep: Path | None,
    modes: Iterable[str],
    out_dir: Path | None,
    loudness_match: bool,
    fade_sec: float,
    crossfade_sec: float,
    curve: str,
    dump_plan: bool,
) -> None:
    keep_segments = _load_keep_segments(metadata, keep)

    if out_dir is None:
        out_dir = video.parent / "qa_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    transcript_words: List[Dict[str, Any]] = []
    if dump_plan and metadata:
        run_dir = metadata.resolve().parent.parent
        transcript_path = run_dir / "transcripts" / "transcript.json"
        transcript_words = load_transcript_words(transcript_path)

    rendered_paths: dict[str, str] = {}
    debug_payload: Dict[str, Any] = {}
    for mode in modes:
        output_path = out_dir / f"{video.stem}_{mode}.mp4"
        debug_records: List[Dict[str, Any]] = []
        render_video_with_cuts(
            video,
            keep_segments,
            output_path,
            transition_mode=mode,
            audio_loudness_match=loudness_match,
            audio_fade_default_sec=fade_sec,
            audio_crossfade_sec=crossfade_sec,
            audio_transition_curve=curve,
            transition_debug=debug_records,
        )
        rendered_paths[mode] = output_path.name
        if dump_plan:
            debug_payload[mode] = enrich_transition_debug(debug_records, transcript_words)

    plan_path: Optional[Path] = None
    if dump_plan:
        plan_path = out_dir / "transition_plan.json"
        plan_path.write_text(json.dumps(debug_payload, indent=2))

    checklist = "\n".join(
        [
            "Audio QA Checklist:",
            "1. Listen with closed-back headphones and low volume to spot pops or distortion.",
            "2. Scrub across transition boundaries for each mode and compare ambience continuity.",
            "3. Confirm dialogue intelligibility above background noise in the loudness-matched mix.",
            "4. Compare fade vs crossfade vs smart exports; note preference and anomalies.",
            "5. Record findings in qa_report.json with timestamps for any issues.",
        ]
    )
    (out_dir / "qa_checklist.txt").write_text(checklist)

    report = {
        "video": str(video),
        "keep_segments": keep_segments,
        "modes": list(modes),
        "loudness_match": loudness_match,
        "outputs": rendered_paths,
        "instructions": checklist.split("\n"),
    }
    if plan_path is not None:
        report["transition_plan"] = str(plan_path)
    (out_dir / "qa_report.json").write_text(json.dumps(report, indent=2))

    click.echo(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
