# Frontend Integration Blueprint

## Purpose
Equip the frontend agent with a clear plan for building a web UI (Next.js recommended) that sits entirely on top of the existing FastAPI service while exposing all pipeline capabilities the CLI already supports.

## Guiding Principles
- **API-first**: All user actions must go through the REST API (`/api/v1`). The frontend never touches local disk or private pipeline modules directly.
- **Feature parity with CLI**: Every control available via CLI flags or environment overrides that is already exposed through the API should be surfaced (or at least accommodated) in the UI.
- **Asynchronous workflow awareness**: Runs can take several minutes. The frontend must handle queued/running states gracefully with optimistic updates and polling.
- **Diagnostics visibility**: Surface artifact links (JSON, logs, rendered MP4) so power users can inspect outputs without leaving the browser.
- **Non-blocking UX**: Users should be able to submit new runs while monitoring existing ones.

## API Surface Summary
Base URL defaults to `http://localhost:8000/api/v1` (configurable via environment in the frontend build).

| Endpoint | Method | Purpose | Notes |
| --- | --- | --- | --- |
| `/health` | GET | Quick status check and metadata about the service. | Shows queue depth, working dir, and config snapshot. Useful for initial load.
| `/runs` | POST | Submit a new run. | Requires absolute `video_path`. Optional `language`, `render`, `generate_titles`, `suggest_broll`, `transition_mode` (`fade`, `crossfade`, `smart`), `llm_refine`, custom `run_id`.
| `/runs` | GET | Paginated run list. | `page` (default 1) and `page_size` (default 20, max 100). Returns `items[]` + `pagination`.
| `/runs/{run_id}` | GET | Detailed run snapshot. | Includes `options`, `artifacts`, `creative`, `cuts_summary`, timestamps, and error messages.
| `/runs/{run_id}/artifacts` | GET | Enumerate artifacts for a run. | Mirrors the `artifacts` array from detail if links need refreshing.
| `/runs/{run_id}/artifacts/{artifact_name}` | GET | Download a specific artifact. | Valid names: `transcript`, `cuts`, `metadata`, `render`, `log`, `clean_script`, `llm_refine`, `transition_plan`, `qa_report`, `llm_metrics`.
| `/runs/{run_id}/transcript` | GET | Convenience alias for transcript JSON. | Same as artifact download but fixed media type.

### Run Status Lifecycle
- `queued` → `running` → `succeeded` or `failed` (occasionally `unknown` if metadata is incomplete).
- Frontend should poll detail endpoint every 2–5 seconds while status is `queued` or `running`.
- Provide retry controls when status is `failed` (resubmission is a new run; API does not support restart).

### Response Schemas (highlights)
- **RunSubmissionResponse**: `{ run_id, status, submitted_at, work_dir, links: { self, artifacts } }`.
- **RunSummaryResponse**: adds timestamps, `artifacts[]`, `error` message.
- **RunDetailResponse**: extends summary with `options` (reflecting effective pipeline config), optional `creative` payload (titles, script, b-roll prompts), and `cuts_summary` (heuristic vs LLM stats).
- Artifacts include `name`, `path` (workspace-relative when inside working dir), optional `url`, `media_type`.
- Errors return `{ code, message, details }` with HTTP status 4xx/5xx.

## Recommended Frontend Architecture
1. **Framework**: Next.js ≥14 with the App Router for file-based routing and server components where useful.
2. **Data Layer**:
   - Create a lightweight typed client around the API (`lib/api-client.ts`). Use TypeScript interfaces mirroring the Pydantic models above.
   - Wrap fetches with React Query or SWR for caching + polling (especially for run detail).
   - Centralize the API base URL via `process.env.NEXT_PUBLIC_GLING_API_BASE` (default `http://localhost:8000/api/v1`).
3. **Pages / Routes**:
   - `/` (Dashboard): lists runs with status badges, submitted/finished timestamps, quick links to detail & artifacts.
   - `/runs/new`: submission form (video path, language, booleans for render/titles/b-roll, selects for transition mode, toggle for LLM refine, optional run id). Include validation for absolute paths.
   - `/runs/[id]`: detail view showing status timeline, options, creative outputs, artifact download buttons, cut stats, log preview.
   - `/health`: optional diagnostics card or incorporate into header status indicator (show queue depth, config provider info).
4. **Components**:
   - `RunStatusBadge`, `ArtifactList`, `RunOptionsSummary`, `CutStats`, `CreativePanel`, `SubmissionForm`.
   - Toast/notification system for submission success/failure.
   - Poller hook: `useRunPoller(runId)` that stops when terminal state reached.
5. **State Handling**:
   - Keep submission form controlled with client-side validation (regex for absolute path on macOS/Linux `^/` and Windows drive pattern). Provide inline errors using API `400` responses.
   - When a run is submitted, optimistically insert into dashboard with status `queued` and rely on poller to update.

## Preserving API Capabilities in the UI
- **Transition Modes**: expose `fade`, `crossfade`, `smart` (e.g., segmented buttons). Document defaults (fallback to config-provided mode when field left blank).
- **LLM Refine Toggle**: simple switch. Default to backend config (i.e., send `null`/omit field) unless user explicitly overrides.
- **Titles/B-roll Flags**: checkboxes for `generate_titles` and `suggest_broll`.
- **Render Control**: toggle to skip rendering when user only wants metadata/transcripts.
- **Language Hint**: optional text input; note that leaving blank lets transcription auto-detect.
- **Custom Run ID**: advanced accordion with pattern help (`[A-Za-z0-9_-]{4,40}`).
- **Artifact Access**: show download buttons (anchor tags pointing to artifact URLs) and allow copying relative paths for CLI follow-up.
- **Error Surfacing**: render `error` from detail payloads prominently with `message` and optional `details`.

## UX Recommendations
- Keep long-running jobs visible with progress states (even if just textual `Running…` with elapsed time).
- Provide filtering/sorting on the dashboard (status filter, search by run id).
- Use skeleton loaders or shimmer for list/detail placeholders.
- Offer a lightweight log viewer (collapsible panel that fetches `pipeline.log` and streams/pretty-prints text).
- For MP4 artifact preview, use HTML5 `<video>` with `controls` while ensuring cross-origin requests succeed (FastAPI already returns appropriate headers when same-origin).

## Implementation Checklist for the Agent
1. **Bootstrap project**: `npx create-next-app@latest frontend --ts --app` (or reuse existing scaffold if provided).
2. **Configure env**: `.env.local` with `NEXT_PUBLIC_GLING_API_BASE=http://localhost:8000/api/v1` (document for users).
3. **Set up HTTP client**: create shared fetch wrapper with error normalization based on `{ code, message }` schema.
4. **Define TypeScript models** mirroring `RunSubmissionRequest`, `RunSubmissionResponse`, `RunSummaryResponse`, `RunDetailResponse`, `ArtifactInfo`, `PaginationMeta`, `ErrorResponse`.
5. **Implement submission form** with client-side schema (e.g., Zod) and server action (POST `/runs`), handling `202` success.
6. **Dashboard page** using paginated list. Provide pagination controls; hit `/runs?page=&page_size=` accordingly.
7. **Run detail page** with polling. Include artifact download buttons, options summary, creative + cuts panels.
8. **Global status indicator** calling `/health` on interval to show API availability + queue depth.
9. **Testing**: write integration tests with Mock Service Worker or Playwright hitting a mocked API; ensure components handle queued→running→succeeded transitions and error states.
10. **Documentation**: update frontend README snippet summarizing env vars and how to start the dev server once implemented.

## Non-Goals / Warnings
- Do **not** bypass the API to read files from `runs/`; artifacts must be accessed via HTTP.
- Avoid hard-coding environment-sensitive paths (e.g., `/Volumes/ExternalSSD/...`). Provide input fields instead.
- No WebSocket or SSE until the backend exposes them; rely on polling for now.
- Keep the frontend stateless regarding long-term storage. All authoritative state lives in the backend registry.

## Future Enhancements (Optional)
- Add artifact previews (JSON viewer, transcript table) once MVP works.
- Allow bulk actions (mass download, cleanup) once API supports them.
- Introduce user-configurable defaults (persist in `localStorage`) for commonly used options like `transition_mode` or `llm_refine`.

With this blueprint the frontend agent can move straight into implementation while respecting the existing API contract and ensuring feature parity with the CLI workflow.
