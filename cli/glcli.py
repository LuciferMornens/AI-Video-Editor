from __future__ import annotations

import json
from pathlib import Path

import click

from gling_local.config import PipelineConfig
from gling_local.pipeline import PipelineOrchestrator


@click.command()
@click.argument("video", type=click.Path(exists=True, path_type=Path))
@click.option("--language", default=None, help="Force transcription language, e.g. 'en'.")
@click.option("--no-render", is_flag=True, help="Skip final video render, only export cut list.")
@click.option("--no-titles", is_flag=True, help="Skip AI title suggestions.")
@click.option("--no-broll", is_flag=True, help="Skip b-roll suggestions.")
@click.option("--no-llm", is_flag=True, help="Disable LLM cut refinement (heuristics only).")
@click.option("--working-dir", type=click.Path(path_type=Path), default=None, help="Override working directory.")
@click.option(
    "--fade",
    "transition_override",
    flag_value="fade",
    help="Render audio transitions using fade in/out only.",
)
@click.option(
    "--crossfade",
    "transition_override",
    flag_value="crossfade",
    help="Render audio transitions using crossfade mode.",
)
@click.option(
    "--smart",
    "transition_override",
    flag_value="smart",
    help="Render audio transitions using smart mode (auto fade vs crossfade).",
)
def main(
    video: Path,
    language: str | None,
    no_render: bool,
    no_titles: bool,
    no_broll: bool,
    no_llm: bool,
    working_dir: Path | None,
    transition_override: str | None,
) -> None:
    config = PipelineConfig.from_env()
    if working_dir:
        config.working_dir = working_dir
    if transition_override:
        config.audio_transition_mode = transition_override
    orchestrator = PipelineOrchestrator(config)
    artifacts = orchestrator.run(
        video,
        language=language,
        render=not no_render,
        generate_titles=not no_titles,
        suggest_broll=not no_broll,
        llm_refine=False if no_llm else None,
    )
    summary = {
        "run_id": artifacts.run_id,
        "work_dir": str(artifacts.work_dir),
        "transcript": str(artifacts.transcript_path),
        "cuts": str((artifacts.work_dir / "artifacts" / "cuts.json")),
        "rendered": str(artifacts.rendered_video) if artifacts.rendered_video else None,
        "metadata": str(artifacts.metadata_path) if artifacts.metadata_path else None,
    }
    click.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
