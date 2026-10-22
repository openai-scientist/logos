# Frontend → Platform API inventory (research features)

Source: scout pass on `ai-research-platform-fe` `origin/dev` `e215116` (2026-10-18), matched to
`services/management`. FE paths are relative to the FE repo; BE paths relative to
`services/management/src/management/`. Basis for `services/management/tests/contract_fe/`.

## Routes the FE calls (all under `/api/v1/projects/{pid}`)

| Method + path | FE caller | Body sent / fields read | BE route |
|---|---|---|---|
| GET `/runs?limit&offset` | `src/lib/api/services/fetch-runs.ts:70` | RunItem (`fetch-runs.ts:18-43`; `token_budget`, `tokens_used`) | `research/router/runs.py:86` |
| GET `/runs/{rid}` (polled 12 s while active) | `fetch-runs.ts:74`, `src/hooks/use-runs-query.ts:35-39` | RunItem | `runs.py:288` |
| POST `/runs` | `fetch-runs.ts:78` | `topic, domains, review_mode` (+ optional `token_budget`, tokens) | `runs.py:122`, `research/schemas/runs.py:31` |
| POST `/runs/{rid}/sync`, `/abandon`, `/pause`, `/resume` | `fetch-runs.ts:82,86,136,140` | none → RunItem | `runs.py:787,866,617,678` |
| GET `/runs/{rid}/events?after&limit` | `src/lib/realtime/run-events.ts:88` | envelope `seq, run_id, ts, type, stage_key, actor, payload, stage_run_id, step_key, phase` | `runs.py:304` |
| GET `/runs/{rid}/events/stream?after` (SSE) | `run-events.ts:128-130` | events `run-event`, `run-ended` (`{status}`), `session-ended` (`{code}`) | `runs.py:338` |
| POST `/runs/{rid}/gates/{gid}` | `fetch-runs.ts:104` | `option_id, note, dropped, kept` (+ ignored `findings, own`) → `{gate_id, resolved_seq}` | `runs.py:454` |
| POST `/runs/{rid}/stages/{sid}/gates/{gid}` | `fetch-runs.ts:117` | `action, option_id, text, params, findings` → `{gate_id, status}` | `research/router/run_stages.py:128` |
| POST `/runs/{rid}/stages/{sid}/accept` | `fetch-runs.ts:129` | `selection{hypothesis_ids}, note` | `run_stages.py:190` |
| GET `/runs/{rid}/artifacts[?schema&version]` | `src/lib/api/services/fetch-artifacts.ts:33,45` | `id, run_id, kind, filename, content_type, size_bytes, sha256, created_at, stage_run_id, schema_id, version, primary, review_round` | `research/router/run_artifacts.py:41` |
| GET `/runs/{rid}/artifacts/{aid}/download` | `fetch-artifacts.ts:30` | blob + `content-disposition`, `content-type` | `run_artifacts.py:88` |
| GET/POST `/runs/{rid}/frame-review`, GET `/frame-reviews` | `fetch-frame-reviews.ts:39,51,58` | FrameReviewItem; submit `approve_all, signals[{id,signal,value,note}], note` | `research/router/frame_reviews.py:128,168,150` |
| GET/POST/PATCH/DELETE `/runs/{rid}/comments[/{cid}]` | `fetch-comments.ts:43,47,56,63` | CommentItem; `body, artifact_id` | `projects/router/comments.py:103,147,195,223` |

No FE call to PI, consultations, engines, model profiles, BYOK, stop, send-back, rerun.

## Literals the FE compares against

- Run status (`src/types/enums.ts:10-18`): `queued, running, awaiting_review, paused, completed, budget_exceeded, failed`. BE also emits `stopped` (not in FE enum).
- Review modes (`src/lib/run-stream/contract.ts:44`): `auto, light, copilot, full` in the FE. The BE has two modes, `light` and `auto`, for `interaction_mode` and `review_mode` (see `fe-contract-changes.md`, two interaction modes).
- Lifecycle event types (`src/lib/run-stream/pipeline-adapter.ts:701-721`): `run.phase_changed, run.gate_opened, decision.recorded, run.gate_closed, stage.status_changed, run.failed, run.cancelled`; phases `reviewing, paused, revising`; schema prefix `"i2h."` (`pipeline-adapter.ts:558`); activity kinds `question.defaulted, agent.message, review.finding, map.node, map.edge`; gate kinds `artifact_review, screen`; actions `comment, approve, answer`; stage statuses `COMPLETED, ACCEPTED, FAILED, STOPPED`; step keys `topic_init, problem_decompose, search_strategy, literature_collect, literature_screen, knowledge_extract, synthesis, hypothesis_gen, argument_map` (`pipeline-adapter.ts:314-325`).
- `error.code === "RUN_ACTIVE"` (`run-store.ts:129`).

## Auth

Cookie session (`withCredentials`), CSRF header `X-CSRF-Token` from `GET /auth/csrf-token` on POST/PUT/PATCH/DELETE (`src/lib/api/core.ts:39-40,129`). Envelope `success, message, data, meta`, failure `error.code` (`src/types/api.ts:10-22`).

## Consequences for Logos

- The i2h → `objective`/`hypothesis` rename must keep the step keys and the `i2h.` schema prefix the FE
  reads, or list the change in `fe-contract-changes.md`.
- Engine `contract_version` is not read by the FE.
