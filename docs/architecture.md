# Local Gling Clone Architecture

## Goals
- Automated transcription with word-level timestamps.
- Intelligent filler-word and silence removal driven by edit decision logic.
- AI-assisted rewrite suggestions (summaries, title hooks) via LLM providers.
- B-roll suggestion and asset alignment workflow.
- REST + CLI surfaces for orchestration.
- Modular components so different ASR/LLM/B-roll providers can be swapped without touching orchestration code.

## System Overview
```
                         ┌────────────────────┐
                         │  Ingestion Service │
                         │ (media.extract)    │
                         └────────┬───────────┘
                                  │
                     audio/video metadata, waveform
                                  │
                      ┌───────────▼────────────┐
                      │ Transcription Service │
                      │ (transcription.*)     │
                      └───────────┬───────────┘
                                  │
                    word-level transcript JSON
                                  │
                ┌─────────────────▼─────────────────┐
                │ Edit Intelligence (edit_logic.*) │
                │  - filler detection               │
                │  - pause detection                │
                │  - topic beats                    │
                └───────────┬───────────┬──────────┘
                            │           │
             keep/cut list  │           │ topic summaries
                            │           │
                 ┌──────────▼────┐   ┌──▼────────────┐
                 │ Render Engine │   │ Content LLM   │
                 │ (media.render)│   │ (llm.*)       │
                 └────────┬──────┘   └─────┬────────┘
                          │                │
            final video w/ smart cuts      │prompt → completions
                          │                │
                    ┌─────▼──────┐   ┌─────▼───────┐
                    │ API (Fast) │   │ CLI Client │
                    └────────────┘   └─────────────┘
```

## Components

### `media.extract`
- Uses `ffmpeg` to demux audio (16 kHz mono wav) and extract frame metadata.
- Provides loudness profiles for silence detection.

### `transcription`
- Default: `faster-whisper` local models (`base`, `medium`, `large-v3`).
- Optional providers: `gpt-4o-transcribe` (OpenAI), classic OpenAI Whisper API, external HTTP services. Provider chosen via config environment variables.
- `gpt-4o-transcribe` path handles automatic chunking for files larger than 25 MB and merges segment timestamps back into a `TranscriptBundle`.
- Returns `TranscriptBundle` → segments + words + diarization labels.

### `edit_logic`
- Filler dictionary + pause thresholds produced from heuristics and config.
- Aligns transcript tokens to produce `CutSpan` objects.
- Adds `Confidence` scoring using ASR probabilities and heuristics to avoid false positives.
- Feeds transcript + heuristic cuts to LLM refinement layer when enabled (limits total removal ratio, minimum cut length).

### `media.render` & `audio_transitions`
- `audio_transitions` builds segment graphs, computes fade lengths, drives smart crossfades, and performs optional LUFS matching with caching.
- `media.render` assembles the final ffmpeg filter graph, logs it at DEBUG, and maps outputs for the renderer.
- Supports policy switches (`fade`, `crossfade`, `smart`) and configurable curves/min ratios; loudness matching clamps gain adjustments to ±6 dB.
- Still supports `--preview` (burnt-in transcript, marked cuts) and `--final` outputs.
- Exports EDL/Final Cut XML for manual review.

### `llm`
- Thin provider layer (OpenAI, Anthropic, local models via `llama.cpp`).
- Tasks: generate summaries, highlight reels, B-roll prompt suggestions.
- GPT-4.1 script doctor receives timestamped transcript text plus heuristic candidate windows, returns polished script + JSON removal spans restricted to those windows, keeping total removal and span length within configured limits.

### `broll`
- Consumes transcript + chapter markers to create keyword queries.
- Integrations: Pexels API, Storyblocks (placeholder). Returns signed URLs or query strings.

### `workflow`
- `PipelineOrchestrator` coordinates steps, persists artifacts in run directory.
- Each run uses a unique UUID with metadata JSON for reproducibility.
- `logging_utils` configures per-run file + optional stdout handlers; logs include transcript summaries, heuristic stats, LLM prompts/responses.

### Tooling Additions
- `cli/audio_qa.py` renders fade/crossfade/smart variants, writes a QA checklist, and stores metadata for headphone review.
- `cli/benchmark_transitions.py` generates deterministic fixtures and records runtime deltas between transition modes.

## Storage Layout
```
project_root/
  runs/
    <run-id>/
      input/
      audio/
      transcripts/
      artifacts/
```

## Extension Points
- Custom heuristics through `plugins/` module auto-discovery.
- Message bus hooks (Kafka / Redis Streams) for scaling.
- Replace ASR or LLM providers without code changes.

## Quality Strategy
- Deterministic unit tests with `pytest` for edit logic.
- Snapshot transcripts for regression checking.
- Synthetic video fixtures to validate ffmpeg cut correctness.
