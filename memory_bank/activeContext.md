# Active Context: GLING Autonomous Editing Pipeline

## Current Work Focus
Monitor the autonomous editing pipeline after enabling loudnorm normalization, branding heuristics, and LLM telemetry; fine-tune parameters based on real-run feedback.

## Recent Changes
- Raised LLM reasoning effort and slack; allowed unbounded cuts with post-snapping safety.
- Added `_snap_llm_cuts` and `_coalesce_llm_cuts` flow to align GPT-5 spans to transcript edges without losing intent.
- Hardened filler padding to avoid mid-word trims; added regression coverage.
- Fixed loudness parser to read modern ffmpeg `ebur128` output and layered loudnorm-based normalization for renders.
- Introduced branding mispronunciation detection feeding GPT-5 candidates and persistent LLM metrics artifacts.

## Next Steps
- Run end-to-end validations on new videos to confirm loudnorm meets target LUFS without clipping.
- Expand `protected_terms` based on additional brand/host feedback; consider UI/env overrides.
- Analyze `llm_metrics.json` across runs to spot trends and adjust prompts if overlap ratio spikes.

## Active Decisions and Considerations
- Maintain heuristics as safety anchors but no longer gate LLM-only spans; rely on snapping + coalescing and branding detectors for protection.
- Keep `llm_window_slack_sec` at 1.0 s while collecting feedback on audible artifacts.
- Loudnorm currently single-pass; monitor for any pumping or peak overs before tuning further.

## Important Patterns and Preferences
- All pipelines must export artifact JSON/TXT for reproducibility (`cuts.json`, `llm_refine.json`, `clean_script.txt`, `qa_report.json`).
- Python code stays under 500 LOC per file with targeted unit/integration tests in `tests/`.
- Use ffmpeg filters for transitions (fade/crossfade), loudnorm normalization, and loudness measurement (`ebur128`).

## Learnings and Project Insights
- GPT-5 can miss desired trims; preserving heuristics for known issues remains valuable.
- Relaxed snapping plus coalescing prevents duplicate removals while preserving autonomy.
- QA parsing must handle both periodic lines and summary blocks to stay robust across ffmpeg versions.
- Branding heuristics can provide deterministic guardrails when GPT-5 misses sensitive wording.
