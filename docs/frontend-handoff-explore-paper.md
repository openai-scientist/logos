# Explore Papers API handoff

All paths are relative to `/api/v1`. Responses use the existing `{"data": ...}` envelope;
mutations require the existing session and CSRF headers. A live smoke test covered an arXiv PDF,
profile generation and a cited answer against a separate migrated PostgreSQL database.

- `GET /projects/{project_id}/papers`: `data` is `{ "enabled": true, "items": [...] }`.
  Each item includes `id`, `project_file_id`, `filename`, `sha256`, `pipeline_version`, `status`,
  `error`, `profile_error`, `chunk_count`, and `profile_preview` (null until available, otherwise
  `{field, topics, paper_type, summary}`). Supported file uploads are
  automatically queued when the service is configured.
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
- A citation is `{ "n": 1, "project_file_id": "uuid", "filename": "paper.pdf",
  "chunk_id": "...", "page": 1, "bboxes": [[1, x0, y0, x1, y1]],
  "page_width": 612, "page_height": 792, "quote": "...", "score": 0.02,
  "support": "strong" }`. `support` is `strong` or `weak`; this lexical heuristic is not
  a proof of entailment. Bboxes use 1-based pages and PDF points from the top left; use the
  PDF.js viewport transform for the current scale and rotation, filtering bboxes by page.
- `POST /projects/{project_id}/explore/sessions/{session_id}/steps/{step_id}/citations/{n}/confirm`
  confirms a citation and returns the saved evidence snapshot with top-level `id`, `project_id`,
  `step_id`, `n`, `project_file_id`, `sha256`, and citation fields. `GET /projects/{project_id}/files/{file_id}/content`
  streams a PDF inline. Removing a file or index with evidence returns `409 PAPER_HAS_EVIDENCE`.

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
PostgreSQL URL), the same token, and a persistent `/models` volume. `PAPERS_EMBEDDING_PROVIDER`
defaults to `local` (BAAI/bge-small-en-v1.5, 384 dimensions); `gemini` requires
`PAPERS_GEMINI_API_KEY` and sends paper text to that provider. Docling and the local embedding
model download their cached files on first use. Parse and embed work runs in one background worker
per service process, and job state and retries are persisted. Scanned PDFs need OCR, which is off;
display equations can be missing, as in the benchmark. A vector extension must be installed before
the management migration even when the optional service is disabled.
