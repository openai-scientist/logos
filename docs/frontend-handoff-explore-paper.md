# Explore Papers API handoff

All paths are relative to `/api/v1`. Responses use the existing `{"data": ...}` envelope;
mutations require the existing session and CSRF headers. A live smoke test covered an arXiv PDF,
profile generation and a cited answer against a separate migrated PostgreSQL database.

- `GET /projects/{project_id}/papers`: `data` is `{ "enabled": true, "items": [...] }`.
  Each item includes `id`, `project_file_id`, `filename`, `sha256`, `pipeline_version`, `status`,
  `error`, `profile_error`, `chunk_count`, and `profile_preview` (null until available, otherwise
  `{field, topics, paper_type, summary}`). Supported file uploads are
  queued for indexing only after a user confirms the document as a paper.
- `POST /projects/{project_id}/papers/{project_file_id}/reindex`: queue another attempt.
- `DELETE /projects/{project_id}/papers/{project_file_id}`: remove the index, retaining the file.
- `GET /projects/{project_id}/papers/{project_file_id}/profile` returns `{project_file_id,
  sha256, profile, model, prompt_version, edited_by, updated_at}`. `PATCH` accepts any subset of
  profile fields: `title`, `authors`, `year`, `field`, `topics`, `paper_type`,
  `research_questions`, `methods`, `datasets`, `key_findings` (`text`, `page`, `chunk_id`),
  `limitations`, `style` (`tone`, `math_density`, `evidence`), `summary`, and `keywords`.
  Null clears an optional text field; omitted fields are preserved. A user-edited profile is not
  overwritten by automatic generation.
- `POST /projects/{project_id}/explore/sessions`: accepts `dataset_version_ids` and
  `paper_file_ids` arrays. `PATCH` of a session accepts either array, replacing its selection.
- `GET /projects/{project_id}/explore/sessions/{session_id}/suggestions` returns an array of up
  to four questions drawn from selected dataset column names and available paper profiles.
- `POST /projects/{project_id}/explore/sessions/{session_id}/ask` accepts
  `{ "question": "...", "scope": "auto", "parent_step_id": null }`; `scope` may be
  `auto`, `data`, or `papers`. A paper step has `kind: "paper_answer"`, `status: "ok"`, and
  `paper_answer: { "answer": "... [1]", "not_found": false, "answered_from": "papers",
  "citations": [...], "source_file_ids": ["uuid"], "sources_snapshot":
  [{"project_file_id": "uuid", "sha256": "...", "pipeline_version": "..."}],
  "retrieval": {"top_k": 6, "took_ms": 123}, "snapshot": {...} }`.
  A question requiring both branches yields `status: "unsupported"` and a `message`.
- `POST /projects/{project_id}/explore/sessions/{session_id}/ask/stream` accepts the same body,
  authentication and CSRF headers, and returns `text/event-stream` instead of the JSON envelope.
  Each frame has an `event` name and JSON `data`: `start` carries `{request_id}`; `progress` carries
  `{at, type, label, sources?}`, where `type` is `route`, `retrieve`, `synthesize`, `code`, or
  `error` and each source is `{id, label, kind: "dataset" | "paper"}`; `result` carries the same
  persisted step object as the ordinary ask response's `data`; `error` carries `{code, message}`.
  The stream ends after `result` or `error` and may contain SSE comment keepalives. Dataset IDs
  identify versions and paper IDs identify project files. Events describe work observed by
  management, not internal model thoughts: the code event appears only if the explorer returned
  code. The persisted result's `progress` includes those emitted events and can be read from the
  normal session/step endpoints. A client may provide `request_id`, or use the UUID in `start` with
  the existing `POST .../ask/{request_id}/cancel`; disconnect cancels work until persistence starts.
  There is no replay or resume after a dropped stream. Exceptions after streaming begins use the
  `error` event with HTTP status 200; an analysis that returns an error step uses a `result` event
  whose `status` is `error`.
- A citation is `{ "n": 1, "project_file_id": "uuid", "filename": "paper.pdf",
  "chunk_id": "...", "page": 1, "bboxes": [[1, x0, y0, x1, y1]],
  "page_width": 612, "page_height": 792, "quote": "...", "score": 0.02,
  "support": "strong" }`. `support` is `strong` or `weak`; this lexical heuristic is not
  a proof of entailment. `section_heading` is taken from the retrieved chunk, and `authors` is
  included only when the matching file hash has a saved profile. Bboxes use 1-based pages and PDF points from the top left; use the
  PDF.js viewport transform for the current scale and rotation, filtering bboxes by page.
- `POST /projects/{project_id}/explore/sessions/{session_id}/steps/{step_id}/citations/{n}/confirm`
  confirms a citation and returns the saved evidence snapshot with top-level `id`, `project_id`,
  `step_id`, `n`, `project_file_id`, `sha256`, and citation fields. `GET /projects/{project_id}/files/{file_id}/content`
  streams a PDF inline. Removing a file or index with evidence returns `409 PAPER_HAS_EVIDENCE`.
  Subsequent session and individual step reads overlay `confirmed: true` and `evidence_id` on the
  matching `paper_answer.citations` entry; the stored answer snapshot is not rewritten. Repeating
  confirmation of the same step and citation number returns the existing evidence ID.

Index states are `queued`, `parsing`, `embedding`, `searchable`, `profiling`, `ready`, or
`failed`; `searchable`, `profiling`, and `ready` may be asked. `PAPERS_OFF` means the optional
service is not configured; `PAPER_NOT_SEARCHABLE`, `PAPER_INDEX_CHANGED`, and
`PAPER_SOURCE_CHANGED` are conflict errors. Profile generation can fail without blocking search;
in that case the status is `searchable` and `profile_error` explains the failure. The service
uses local embeddings by default; changing providers requires reindexing.

## Runtime setup

The deploy Compose stack builds PostgreSQL 16 Alpine with pgvector and starts `papers` without a
public port. Run the existing management migrations before starting the service. Management uses
`PAPERS_SERVICE_URL` and `PAPERS_SERVICE_TOKEN`; the service uses `PAPERS_DATABASE_URL` (a psycopg
PostgreSQL URL), the same token, a persistent `/models` volume (Docling's files) and
`PAPERS_MANAGEMENT_URL` (default on the stack: management's `/api/v1`), where it reads the embedding
settings with its token (`GET /internal/papers/embedding`, cached a minute). Docling downloads its
cached files on first use. Parse and embed work runs in one background worker per service process,
and job state and retries are persisted. Scanned PDFs need OCR, which is off; display equations
can be missing, as in the benchmark. A vector extension must be installed before the management
migration even when the optional service is disabled.

Documents are embedded on a remote provider; nothing runs a model on the server. Platform admins
choose it in **Models & Providers → Connections → Embedding model**: a provider, a model and that
provider's key. Providers: Hugging Face (Inference API; its key is the platform's `huggingface`
integration key, which research runs use too), OpenAI, Google Gemini, Jina AI, and any
OpenAI-compatible `/embeddings` endpoint (base URL, key optional: Ollama, vLLM, …). The other
providers' keys are kept as `embedding_<provider>` integration secrets that only Papers reads; they
are not listed with the integrations nor given to research runs.

| Route | Notes |
| --- | --- |
| `GET /api/v1/admin/embedding` | `{provider, model, base_url, default_provider, default_model, version, dimensions: 384, providers: [{id, label, models, needs_key, needs_base_url, key_link, shared_key, key_configured, key_updated_at}]}`; `model: null` until an admin saves one (Papers then uses the defaults). |
| `POST /api/v1/admin/embedding/test` | Body `{provider?, model?, base_url?, api_key?}`; embeds a sample (the saved values otherwise). 503 `EMBEDDING_UNAVAILABLE` names the reason: refused key, no credits, unknown model, or a model that does not give 384 dimensions. |
| `PUT /api/v1/admin/embedding` | Body `{provider, model, version, base_url?, api_key?}`; recent sign-in. Tests first, then saves the key (when sent) as that provider's, and the choice; answers `{provider, model, version, latency_ms, reindexing}`. 409 when `version` is stale. |

The store keeps 384 dimensions. OpenAI, Gemini and Jina are asked for 384-dimension vectors;
Hugging Face and OpenAI-compatible models must give 384 themselves. Saving queues for reindexing
every document indexed with another embedding, and every failed one; until it is reindexed, a
document indexed with the earlier local model cannot be searched (409 `PAPERS_REINDEX_REQUIRED`).
Each document's pipeline version names its provider and model, so a search embeds the question
with the embedding that indexed each document, using that provider's saved key.

## Document classification and confirmation

Documents remain project files. Uploading a PDF, DOCX or supported text file creates a durable
classification job, regardless of whether Papers is enabled; CSV/Excel and dataset ingestion are
unchanged. The Explore model receives a bounded text preview and filename, so its configured
provider may receive that content. It suggests `paper`, `other`, or an uncertain result; it does
not make the decision and its rationale is not a confidence guarantee. Extraction uses the first
two PDF pages, bounded DOCX text, or a text prefix; scanned PDFs without extracted text yield an
uncertain result. Provider or parser failures retry up to three times and are returned without
provider details; a user may retry manually.

Project-file upload and list include `classification`, and
`GET /projects/{p}/files/{id}/classification` returns the same object: `project_file_id`, `sha256`,
`status` (`not_requested`, `queued`, `running`, `suggested`, `uncertain`, `failed`), `suggestion`
(`paper`, `other`, or null), `rationale`, `model`, `prompt_version`, `input_scope`, `error`,
`attempts`, `confirmed_type` (`paper`, `other`, or null), `confirmed_by`, `confirmed_at`,
`updated_at`, and `legacy_indexed`. Suggestion status and confirmation are independent.
`POST /projects/{p}/files/{id}/classification/suggest` creates or retries a suggestion;
`PUT /projects/{p}/files/{id}/classification` with `{"type":"paper"}` or `{"type":"other"}`
records a contributor's explicit decision. Repeating the same confirmation is idempotent. A paper
decision creates an indexing job even if Papers is temporarily disabled; processing resumes when
it is available. Paper indexing and profile generation require that decision. A document confirmed
`other` disappears from new Papers selections, and existing sessions cannot ask with it selected.

Migration 0135 does not classify or relabel historical files and does not delete indexes, chunks,
profiles, evidence, or answer snapshots. Existing active indexing jobs are paused until confirmation;
already indexed unconfirmed files remain visible as legacy sources for compatibility and are flagged
`legacy_indexed` on their project-file classification. Users can request a suggestion or directly
confirm an existing file; `other` preserves the old index and historical citations while preventing
new paper use, and changing back to `paper` queues reindexing. Automatic backfill is deliberately
not performed.
