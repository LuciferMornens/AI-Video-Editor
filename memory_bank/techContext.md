# Tech Context: GLING Autonomous Editing Pipeline

## Technologies Used
- Python 3.12 inside managed virtualenv (`.venv`).
- ffmpeg/ffprobe 8.0 for audio extraction, filters, loudnorm normalization, renders, and QA.
- GPT-5 via OpenAI Responses API for editing decisions and creative assists.
- Pytest for automated unit/integration coverage.

## Development Setup
- Activate env with `source .venv/bin/activate`; install via `uv`/`pip` per `pyproject.toml`.
- Tests run with `pytest`; integration suites exercise media rendering where feasible.
- Runs stored under `runs/<id>/` with structured subfolders (`input/`, `audio/`, `transcripts/`, `artifacts/`).

## Technical Constraints
- Files kept under 500 LOC to maintain readability.
- No network access during tests aside from allowed APIs; run artifacts must be deterministic offline.
- ffmpeg command paths must respect cross-platform quoting; rely on subprocess.

## Dependencies
- Pydantic for config validation.
- dotenv for env loading.
- deepgram SDK / faster-whisper / openai client optional based on configuration.
- pytest + anyio for testing.

## Tool Usage Patterns
- `ffmpeg` invoked through `subprocess.run` with explicit filters (fades, acrossfades, loudnorm, ebur128).
- `rg`, `python3`, `apply_patch`, and `pytest` are standard CLI tools for inspection and editing.
- Logging routed through Python `logging`, storing long-form prompts/responses via helper `log_blob`.
