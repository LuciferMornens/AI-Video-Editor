# System Patterns: GLING Autonomous Editing Pipeline

## System Architecture
- CLI orchestrator (`gling_local/pipeline.py`) coordinates transcription, heuristics, LLM refinement, media rendering, and artifact export within `runs/<id>/`.
- Transcription providers (`gling_local/transcription.py`) normalize word-level timing for heuristics and snapping.
- Editing heuristics (`gling_local/edit_logic.py`) provide deterministic filler/silence/semantic candidates.
- Protected-term heuristics flag branding mispronunciations for GPT-5 review.
- LLM client (`gling_local/llm.py`) crafts prompts, parses JSON, and enforces duration/ratio constraints.
- Media module (`gling_local/media.py`) extracts audio, builds ffmpeg graphs, renders video, and runs QA.

## Key Technical Decisions
- Use Pydantic `PipelineConfig` to centralize runtime knobs and expose env overrides.
- Keep GPT-5 autonomy but enforce safety through snapping to transcript/heuristic boundaries.
- Merge heuristics and LLM cuts via `_merge_reasons` to preserve provenance for downstream QA.
- Apply ffmpeg loudnorm in-filter to meet configured LUFS targets without additional passes.

## Design Patterns in Use
- Functional helpers for cut math (`_cut_overlap`, `_dedupe_llm_cuts`, `_coalesce_llm_cuts`).
- Dependency injection via `PipelineConfig` (e.g., choosing transcription/LLM providers).
- Artifact-based logging: every significant step writes persisted JSON/TXT for inspection.

## Component Relationships
- `PipelineOrchestrator` feeds transcripts into `edit_logic`, `llm`, and `media` sequentially.
- `llm.refine_cuts` consumes candidate windows from heuristics and returns spans to media.
- `media.render_video_with_cuts` consumes keep segments derived from final cuts, applies loudnorm, and writes QA metrics used by metadata.

## Critical Implementation Paths
- Transcript → heuristics → LLM → `_snap_llm_cuts` → `_coalesce_llm_cuts` → merge → keep segments → ffmpeg render.
- Loudness QA: rendered video → `measure_audio_loudness` → `qa_report.json`/metadata, now tolerant to new ffmpeg summaries and aligned with loudnorm output.
- LLM telemetry: `_llm_metrics_summary` → `llm_metrics.json` for overlap/unique/confidence analytics.
