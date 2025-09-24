# Memories – 23 Sep 2025, 23:50

## First Contact & Ground Rules
- Ran `date` on entry to anchor at 23:32 CET and revisited the 22:05 memory to stay aligned with the audio-transition refactor objectives.
- Operating under the standing mandates: production-ready changes only, additive diffs, no approval flow, networking available.

## Context Refresh
- Re-read `cli/glcli.py`, `gling_local/pipeline.py`, and `docs/memories_sep23_2205.md` to internalize the new transition override flags and transition-plan instrumentation.
- Inspected the FastAPI stack (`api/app.py`, `routes/runs.py`, `services/registry.py`, schemas) to map existing capabilities and missing parity with the CLI workflow.

## API Parity Implementation
- Added an `audio_transition_mode` parameter to `PipelineOrchestrator.run`, plumbing it through render planning and metadata so recorded configs reflect the effective mode rather than the default.
- Extended `RunRegistry` to accept, validate, and persist `transition_mode`, broadened supported artifacts to include `transition_plan`, `qa_report`, and `llm_metrics`, and ensured disk refresh restores the chosen mode.
- Updated FastAPI request/response schemas plus `/api/v1/runs` handlers so clients can request fade/crossfade/smart explicitly and discover the expanded artifact set via URLs.
- Synced `tests/_stubs.py` to emulate the new artifacts/mode handling, keeping registry tests deterministic.

## Testing & Validation
- Installed project + dev extras into Python 3.10.18 with `python3.10 -m pip install -e '.[dev]'` (aligns with `requires-python >=3.10`).
- Ran targeted suites (`python3.10 -m pytest tests/test_run_registry.py tests/test_api_restart.py tests/test_transition_plan.py`) then the full `python3.10 -m pytest`; all 35 tests pass, only the pydantic Config deprecation warning remains.

## LLM Prompt & Boundary Refinement (00:30 CET)
- Reworked the LLM cut system/user prompts to emphasize autonomous removal of redundancy and dull stretches while preserving unique insights, ensuring the assistant rewrites valuable content instead of deleting it.
- Tightened LLM cut snapping by introducing a `llm_pause_boundary_sec` guard and priority-weighted boundary selection so removals prefer genuine pauses and heuristic anchors over arbitrary word edges.
- Adjusted `_snap_llm_cuts` tests to cover the nearest-boundary behavior and confirmed the sharper snapping still generates valid JSON across the suite.
- Full `python3.10 -m pytest` rerun remains green (35 passed, 1 known pydantic warning).

## Waveform-Aware Filler Cleanup (00:40 CET)
- Added waveform refinement knobs (`filler_waveform_*`) and a PCM analyzer so detected fillers expand to true silence boundaries using the extracted audio rather than trusting ASR timestamps.
- Pipeline now reprocesses filler spans right after detection, logging the before/after windows so we can audit trims in `pipeline.log`.
- New regression test synthesizes an overlong “um” and verifies the refined span trims the audible tail without touching the next word.
- Full suite still passes (`python3.10 -m pytest`, 36 tests) with the expected pydantic warning.

## Heuristic-Only Runs (00:55 CET)
- Introduced per-run overrides for LLM cut refinement: CLI flag `--no-llm`, API payload field `llm_refine`, and internal run registry plumbing now let us skip GPT edits without changing config defaults.
- `PipelineOrchestrator.run` exposes the same override so orchestration layers decide on a run-by-run basis; metadata records whether LLM was configured or engaged.

## Pause Cut Validation (01:10 CET)
- Added waveform validation for pause heuristics so we only drop stretches that are actually quiet; noisy gaps are now rejected before rendering.
- The transition plan shrinks to fewer segments (no more phantom silence cuts), reducing the repeated fades that were warping the audio.
- Tests cover the new validator and the API/CLI toggles keep passing (`python3.10 -m pytest`, 39 tests).

## Adaptive Fades & Short-Keep Guard (01:20 CET)
- Fades now scale with clip length so sub-second keeps get ~15–30 ms ramps instead of the old fixed 40 ms, keeping speech intact while still hiding splice clicks.
- Any keep shorter than 0.75 s causes the adjacent heuristic removal to be dropped, preventing the pipeline from carving tiny islands of audio that sounded distorted.
- Expanded the config/env knobs (`GLING_MIN_KEEP_DURATION_SEC`) and added regression coverage; full suite remains green (`python3.10 -m pytest`, 40 tests).

## Contextual "so" Handling (01:25 CET)
- Updated filler detection so "so" only gets trimmed when it sits inside a filler cluster (e.g., "um so uh"). Structural uses like "So I always…" now stay in the transcript, eliminating the half-word artifacts.
- Added regression coverage to lock in the behavior; full test suite remains green (`python3.10 -m pytest`, 42 tests).

## Duplicate-Only LLM Prompts (01:30 CET)
- Refocused the LLM system/user prompts so GPT only flags redundant or duplicate content. All rewriting, filler trimming, and tone adjustments are explicitly forbidden in the instructions now.
- Clean script output is optional and must match the original wording minus duplicates, preventing unintended edits when the LLM is enabled.
- Added 95% confidence requirement and a “no partial trims” rule so the assistant keeps borderline spans intact instead of shaving mid-sentence. (`python3.10 -m pytest`, 42 tests.)

## Higher-Fidelity Deepgram Audio (01:35 CET)
- Made the demux step configurable and bumped the default transcription WAV to 32 kHz mono PCM, so Deepgram gets cleaner input without the 16 kHz downsample artifacts.
- New knobs: `GLING_TRANSCRIPTION_AUDIO_SAMPLE_RATE`, `GLING_TRANSCRIPTION_AUDIO_CHANNELS`, `GLING_TRANSCRIPTION_AUDIO_FORMAT`. (`tests/test_media_integration.py`).

## Documentation & CLI/Request Updates
- Augmented README API instructions with both the smart-mode template and a copy-ready fade-only curl example pointing at `/Volumes/ExternalSSD/video-recordings/app.mp4` with titles/b-roll disabled.

## Files Touched (chronological)
1. `gling_local/pipeline.py` – transition-mode override, metadata snapshot updates, LLM toggle, waveform pause validation, short-keep guard.
2. `api/services/registry.py` – transition validation, artifact exposure, disk refresh parity, per-run `llm_refine` plumbing.
3. `api/schemas/runs.py` – request/response schema updates, media type table expansion, `llm_refine` field.
4. `api/routes/runs.py` – wiring `transition_mode` and `llm_refine` into submission flow.
5. `tests/_stubs.py` – stub orchestrator emits transition plan/QA artifacts, records mode/LLM settings.
6. `tests/test_run_registry.py` – assertions for transition mode persistence, LLM toggle, artifact availability.
7. `README.md` – fade-only curl example, `llm_refine` payload docs, CLI flag call-out.
8. `docs/memories_sep23_2350.md` – this log.
9. `cli/glcli.py` – adds `--no-llm` flag passing through to the orchestrator.
10. `tests/test_api_runs.py` – API coverage for the new `llm_refine` option.
11. `gling_local/config.py` – filler/pause waveform knobs, min-keep setting, env wiring.
12. `gling_local/edit_logic.py` – waveform refiners for fillers/pauses plus short-keep filtering helper.
13. `gling_local/audio_transitions.py` – adaptive fade length tuning per segment duration.
14. `tests/test_edit_logic.py` – regression tests for filler/pause refinement and keep filtering.
15. `tests/test_media_transitions.py` – expectations updated for dynamic fades.

## Next Steps to Consider
- Silence the pydantic Config warning by migrating remaining models to `ConfigDict` for warning-free test runs.
- If external callers need preset lists, consider a `/api/v1/options/transitions` endpoint returning supported audio modes.
- Monitor future changes for additional artifacts to keep `SUPPORTED_ARTIFACTS` in sync between CLI and API surfaces.

## Deepgram Utterance Windows (24 Sep 2025, 14:15 CET)
- Added `GLING_DEEPGRAM_UTTERANCES`, `GLING_DEEPGRAM_UTT_SPLIT`, and `GLING_DEEPGRAM_UTTERANCE_WINDOW_MIN_DURATION` knobs so we can tune Deepgram's utterance segmentation without code changes; defaults mirror Deepgram's 0.8 s silence split.
- The transcription bundle now stores each Deepgram `utterance_id` and the pipeline feeds those spans into LLM candidate windows, giving GPT pause-aligned anchors instead of heuristic-only slices. Logged tests: `python3.10 -m pytest` (43 passed, 1 expected warning).

## LLM Professional Cut Pass (24 Sep 2025, 16:05 CET)
- Retuned the LLM system/user prompts to authorize full professional-grade edits (pacing, mistakes, filler) while insisting on verbatim accuracy for kept lines and millisecond-precise timestamps. Cuts now require ≥0.95 confidence and explicit reasons such as `rambling` or `pacing` instead of just `redundancy`.
- Updated README to describe the refiner as a finishing editor rather than a duplicate-only pass. Tests: `python3.10 -m pytest` (45 passed, 1 expected warning).

## Smoother Fade Transitions (24 Sep 2025, 19:45 CET)
- Fade mode transitions now keep a configurable 60 ms safety ramp even when silence is scarce, so the next word doesn't snap in after a cut. Added `audio_fade_fallback_sec` / `GLING_AUDIO_FADE_FALLBACK_SEC` and wired it through `render_video_with_cuts` and the transition planner. Tests: `python3.10 -m pytest` (48 passed, 1 expected warning).
- Added `audio_fade_micro_crossfade_sec` / `GLING_AUDIO_FADE_MICRO_CROSSFADE_SEC` so fade mode can auto-insert tiny crossfades when adjacent segments have no measurable quiet, eliminating the abrupt gap while still honouring fade-first mode. Tests: `python3.10 -m pytest` (50 passed, 1 expected warning).
