# Gling.ai Local Clone

This repository provides a local-first replica of the core productivity features offered by [gling.ai](https://www.gling.ai/): automatic transcription, filler-word and silence removal, LLM-assisted script polish, and b-roll cue suggestions. Everything runs on your workstation so you can keep creative workflows private.

## Features
- High-quality transcription via local `faster-whisper` (with optional OpenAI Whisper fallback).
- Intelligent cut detection that combines filler-word patterns and adaptive silence removal.
- Automatic render using `ffmpeg` with concatenated keep segments.
- Creative assists: AI-generated title ideas and b-roll search prompts with optional Pexels lookup.
- GPT-4o script doctor that rewrites the transcript, flags redundant stretches, and drives precision cuts while keeping breathing room.
- LLM-guided cut refinement plus full per-run logging (`runs/<id>/artifacts/pipeline.log`) capturing transcription stats, AI prompts/responses, edited script, and render steps.
- Full per-run logging (written to `runs/<id>/artifacts/pipeline.log`) capturing transcription stats, heuristic decisions, LLM prompts/responses, and render steps.
- CLI and FastAPI services for automation or integration into existing pipelines.

## Quickstart

### Prerequisites
- Python 3.10+
- [`ffmpeg`](https://ffmpeg.org/) installed and available on `$PATH`.
- (Optional) GPU for faster Whisper inference.

### Installation
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env  # then edit with your keys/preferences
```

### Environment
Set environment variables to select providers:
```bash
export GLING_TRANSCRIPTION_PROVIDER=faster_whisper  # or openai_whisper
export GLING_WHISPER_MODEL=medium
export OPENAI_API_KEY=sk-...                        # if using OpenAI
export GLING_LLM_PROVIDER=openai                   # enable GPT-4o editing
export GLING_LLM_MODEL=gpt-4o                      # default model
export GLING_LLM_CUT_REFINE=true                   # keep LLM guardrails on
export GLING_LLM_TRANSCRIPT_MAX_CHARS=12000        # truncate prompt if needed
export GLING_LLM_CUT_MAX_DURATION=15               # longest allowed removal
export GLING_LLM_CUT_EXTEND_SEC=1.0                # window padding for cuts
export GLING_LOG_LEVEL=DEBUG                       # capture detailed traces
export GLING_LOG_TO_STDOUT=true                    # mirror logs in console
export PEXELS_API_KEY=your-key                     # optional b-roll
```

### Run via CLI
```bash
python -m cli.glcli /path/to/video.mp4 --language en
```
Outputs include transcript JSON, cut list, rendered video, and metadata under `runs/<run-id>/`.
AI rewrite + cut reasoning land in `artifacts/clean_script.txt`, `artifacts/llm_refine.json`, and the run log.

### Run via API
```bash
uvicorn api.main:app --reload
```
POST to `/process` with a JSON payload:
```json
{
  "video_path": "/absolute/path/to/video.mp4",
  "language": "en"
}
```

## Project Layout
- `docs/architecture.md` – system design and extension points.
- `gling_local/` – core pipeline modules (audio, transcription, edit logic, LLM, b-roll, orchestration).
- `cli/glcli.py` – command-line interface.
- `api/main.py` – FastAPI service.

## Next Steps
- Add diarization (speaker detection) to improve dialogue-heavy videos.
- Train statistical filler detectors with logistic regression on word embeddings.
- Extend renderer with auto-punch-in (zoom) filters for visual variety.
- Ship a lightweight React front-end to browse runs and approve edits.

## Testing
```bash
pip install .[dev]
pytest
```
(Initial unit tests TBD.)
