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
@click.option("--working-dir", type=click.Path(path_type=Path), default=None, help="Override working directory.")
def main(
    video: Path,
    language: str | None,
    no_render: bool,
    no_titles: bool,
    no_broll: bool,
    working_dir: Path | None,
) -> None:
    config = PipelineConfig.from_env()
    if working_dir:
        config.working_dir = working_dir
    orchestrator = PipelineOrchestrator(config)
    artifacts = orchestrator.run(
        video,
        language=language,
        render=not no_render,
        generate_titles=not no_titles,
        suggest_broll=not no_broll,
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
