# Local Gling Clone Architecture (As of 23 Sep 2025)

## Objectives
- End-to-end local pipeline that mirrors gling.ai editing: ingest video, transcribe, decide cuts, render, and surface creative assists.
- Provide both CLI and REST surfaces with identical capabilities (transition policies, artifact exports, metadata).
- Keep components swappable: ASR, LLM, b-roll, and render heuristics are injected through `PipelineConfig` and environment variables.
- Ship production-grade diagnostics: transition plans, QA checklists, logs, and metrics accompany each run.

## High-Level Flow
```
┌────────────┐   staged copy    ┌─────────────┐    transcript    ┌─────────────────┐
│ CLI / API  ├─────────────────►│ PipelineOps │─────────────────►│ Edit Heuristics │
└────┬───────┘                  │ (pipeline)  │                   │ (edit_logic)    │
     │ run request              └─────┬───────┘                   └────┬────────────┘
     │                                     │                          │ merged cuts
     │                                     │ creative + transitions   │
     │                           ┌────────▼────────┐        ┌────────▼─────────┐
     │                           │ Transcription   │        │ LLM Refinement   │
     │                           │ (transcription) │        │ (llm)            │
     │                           └────────┬────────┘        └────────┬─────────┘
     │                                    │                           │
     │                         ┌──────────▼──────────┐   silence      │
     │                         │ Audio Planning      │◄──────────────┘
     │                         │ (audio_silence +    │
     │                         │  audio_transitions) │
     │                         └──────────┬──────────┘
     │                                    │ fades/crossfades + plan
     │                         ┌──────────▼──────────┐   loudness, artifacts
     └────────────────────────►│ Renderer & Exports  │────────────────────────┐
                               │ (media + transition │                        │
                               │  plan + metadata)   │                        │
                               └──────────┬──────────┘                        │
                                          │ run directory                     │
                                          ▼                                   ▼
                                   On-disk artifacts                 API/CLI response
```

## Core Modules (`gling_local/`)

### `pipeline.py`
- `PipelineOrchestrator` is the single entry-point for both CLI and API.
- Responsibilities by phase:
  1. **Staging** – copies source video under `runs/<run-id>/input/` and creates per-run directories.
  2. **Extraction** – `media.extract_audio` demuxes WAV, storing under `audio/`.
  3. **Transcription** – delegates to provider selected in `PipelineConfig` (default `faster_whisper`); persists JSON + human-readable transcripts.
     Deepgram runs now request `utterances` with a configurable `utt_split`, and we persist each `utterance_id` so downstream heuristics can treat utterances as atomic windows.
  4. **Heuristic Cuts** – `edit_logic` derives filler/pause cuts, merges spans, and prepares metrics.
     If Deepgram utterances are present, we also emit per-utterance candidate windows that feed the LLM redundancy pass.
  5. **LLM Refinement (optional)** – `llm` module refines cuts and produces cleaned scripts/titles/b-roll suggestions depending on config switches.
  6. **Render Prep** – computes keep segments, allocates artifact paths, and primes audio transition debug collectors.
  7. **Rendering** – `media.render_video_with_cuts` renders video with transition overrides, feeding `transition_debug` records.
  8. **Diagnostics** – `transition_plan.write_transition_plan` enriches fades with transcript windows; `media.measure_audio_loudness` logs LUFS & range.
  9. **Metadata** – writes `metadata.json` summarizing config (including the effective `audio_transition_mode`), cuts, QA metrics, creative assists, file paths.
- Returns `PipelineArtifacts` with key paths for downstream services.

### `config.py`
- `PipelineConfig` (Pydantic model) centralizes defaults and environment-driven overrides: transcription/LLM providers, audio transition knobs, loudness targets, working directory, etc.
- `from_env()` reads `GLING_*` variables so CLI/API share configuration without code changes.

### `transcription.py`
- Provider factory `build_transcriber` selects between `faster_whisper`, OpenAI Whisper, Deepgram Nova, or external HTTP executors.
- Emits `TranscriptBundle` with segments/word-level metadata used in heuristics and transitions.

### `edit_logic.py`
- Detects filler words (using configurable dictionary/padding) and pause-based cuts; merges overlaps and dedupes.
- Offers helper summaries (coverage, confidence) consumed during metadata assembly.

- `audio_silence.py` & `audio_transitions.py`
- `audio_silence` measures leading/trailing silence with ffmpeg `silencedetect`, attaching `SilenceProfile` data to segments.
- `audio_transitions` uses silence info and config thresholds to choose fade vs crossfade durations, respecting minimum clip ratios, configurable fallback ramps, and micro-crossfades that automatically bridge hard cuts when no silence is available.
- Debug data records per-segment overlap, gain, silence stats for transition plan exports.

### `media.py`
- Houses ffmpeg orchestration: extracting audio, computing keep segments, rendering the final cut, measuring integrated loudness, and exporting auxiliary assets (cut lists, A/V metrics).
- Accepts transition settings from pipeline to keep CLI/API behavior in sync.

### `transition_plan.py`
- Loads transcript words and enriches transition debug records with head/tail tokens and word overlap heuristics.
- Writes `transition_plan.json` for both pipeline runs and QA renders.

### `llm.py`
- Builds provider-specific clients (OpenAI GPT-5, Anthropic, Ollama) depending on config.
- Generates titles, b-roll prompts, and script rewrites while enforcing duration/coverage guardrails.

### `broll.py`
- Translates LLM prompt output into provider-ready search queries (Pexels, Storyblocks, etc.).

### `logging_utils.py`
- Configures per-run file logging (`runs/<id>/artifacts/pipeline.log`) with optional stdout mirroring and blob truncation helpers for large transcripts.

### `types.py`
- Shared dataclasses for transcripts, cuts, and pipeline artifacts.

## Interfaces

### CLI (`cli/`)
- `glcli.py` – primary entry point (`python -m cli.glcli <video>`). Flags mirror `PipelineConfig` overrides:
  - `--fade`, `--crossfade`, `--smart` enforce audio transition policy.
  - `--no-render`, `--no-titles`, `--no-broll`, `--language`, `--working-dir` adjust pipeline behavior.
  - Prints JSON summary containing run id, working directory, transcript/cut paths, rendered output.
- `audio_qa.py` – renders comparative fade/crossfade/smart outputs using existing keep segments, dumps QA checklist, `transition_plan.json`, and `qa_report.json` inside a QA directory.
- `benchmark_transitions.py` – measures runtime of transition strategies for regression tracking.

### API (`api/`)
- `app.py` builds the FastAPI application with a lifespan context:
  - Instantiates `PipelineConfig`, `PipelineOrchestrator`, and `RunRegistry` once.
  - On startup, `RunRegistry.refresh_from_disk()` rebuilds state from existing run directories.
- `services/registry.py` maintains in-memory run records with async task execution:
  - Validates submissions (absolute video path, optional `transition_mode` ∈ {fade,crossfade,smart}).
  - Queues `PipelineOrchestrator.run(...)` inside `asyncio.to_thread` to keep FastAPI loop responsive.
  - Tracks artifact paths (including `transition_plan`, `qa_report`, `llm_metrics`) and enforces working-directory containment before serving downloads.
- `routes/runs.py` exposes REST endpoints under `/api/v1/runs`:
  - `POST /runs` submit a run with transition overrides, titles/b-roll switches, language hints.
  - `GET /runs` paginated listing; `GET /runs/{id}` detailed snapshot including options and creative payloads.
  - `GET /runs/{id}/artifacts` enumerates available artifacts; `GET /runs/{id}/artifacts/{name}` streams files (cuts, metadata, render, transition_plan, etc.).
  - `GET /runs/{id}/transcript` convenience endpoint for transcript JSON.
- `routes/health.py` reports process liveness and working directory stats (run count, disk path).

## Artifacts & Directory Layout
Each run lives under `runs/<run-id>/`:
```
input/                # staged original video
audio/audio.wav       # extracted wave
transcripts/          # transcript.json + human-readable variants
artifacts/
  cuts.json
  llm_cuts.json (optional)
  transition_plan.json
  qa_report.json
  llm_metrics.json
  metadata.json
  pipeline.log
  clean_script.txt (if LLM script doctor runs)
  llm_refine.json (optional prompt/response dump)
  <video>_cut.mp4 (when render=True)
```
Additional QA outputs (from `audio_qa.py`) live alongside the source video under `<video>/../qa_outputs/` with mode-specific MP4s and transition plan files.

## Configuration Surface
- Environment variables prefixed with `GLING_` drive most behavior (`GLING_AUDIO_TRANSITION_MODE`, `GLING_WORKING_DIR`, provider keys, loudness targets, etc.).
- Pydantic ensures type validation; defaults favor an entirely local flow (faster-whisper + no external LLM).
- CLI flags or API payload fields override config for a single run (e.g., `transition_mode` forcing `fade`).

## Observability & Diagnostics
- `transition_plan.json` exposes per-cut silence/gain/word overlap data for debugging doubled words.
- `qa_report.json` captures loudness metrics and checklist instructions.
- Run logs include transcript previews, cut statistics, LLM interactions, and loudness warnings.
- API responses bubble up artifact URLs so remote clients can inspect diagnostics without filesystem access.

## Testing Strategy
- Pytest suite (35 tests) covers:
  - Run registry lifecycle (`tests/test_run_registry.py`, `tests/test_api_restart.py`).
  - Audio transition heuristics (`tests/test_media_transitions.py`), transition-plan enrichment, loudness checks, and ffmpeg integration stubs.
  - Edit-logic scenarios, LLM guardrails, and API contract tests (`tests/test_api_runs.py`).
- Tests rely on `tests/_stubs.py` which simulates pipeline runs while producing transition plans and metadata consistent with production code.

## Future Considerations
- Replace remaining Pydantic class-based Config usage with `ConfigDict` to eliminate deprecation warnings.
- Optional discovery endpoint for supported transition policies or providers to assist remote clients.
- Potential job queue abstraction if concurrency beyond local async tasks is required.
