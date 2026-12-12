# Content name suggestions

This contract supplements the library endpoints. Original dataset `name`, version
`original_filename`, package resource names/paths, project file `filename`, IDs and hashes
remain unchanged by name generation. No migration or deployment is implied by this document;
the backend requires Alembic revision `20261212_0138`.

The added dataset and collection-resource `/profile` endpoints have been removed.
Dataset previews continue through the established preview endpoints and privacy policy.

## Automatic semantic display names

A management worker processes newly uploaded platform raw datasets (including packages)
and newly queued papers after they become searchable. Eligibility is stored at creation;
legacy records are never scanned or automatically backfilled. The worker checks the uploader's
current contributor and dataset-read access, project state, dataset seals and outcomes, and paper
classification and hash before generation and again before saving. It stores at most three
attempts for transient or unexpected failures, isolates each item, and recovers expired leases.
Paper indexing that is still running remains pending without consuming an attempt. A skipped item
settles as unavailable; use an explicit retry if its access or source condition later changes.

The following POST endpoints require an active session, CSRF header and contributing project role.
No JSON body is needed; `?refresh=true` is the explicit retry for existing or unavailable records.

- `/api/v1/projects/{project_id}/datasets/{dataset_id}/versions/{version_id}/name-suggestion`
- `/api/v1/projects/{project_id}/papers/{paper_id}/name-suggestion`

`paper_id` may be the paper index ID or its project file ID. For an explicit retry, wait until
paper status is `searchable`, `profiling` or `ready`. Dataset sources must be active raw versions
stored on the platform. A repeated call uses the persisted result; never poll this endpoint in a
loop. List responses may expose `name_suggestion.status` as `pending` or `running` while the
worker processes a new source; these states are not generated suggestions.

The API envelope's `data` has:

| Field | Meaning |
|---|---|
| `status` | `suggested`, `uncertain`, or `unavailable` |
| `name` | Grounded semantic suggestion, or `null` |
| `display_name` | Effective label honoring explicit user edits; otherwise suggestion or original |
| `original_name` | Canonical dataset name or original paper filename |
| `name_edited` | Whether the effective label is protected by a user edit |
| `source_id`, `sha256` | Dataset version ID or paper project file ID, and source hash |
| `input_scope` | `schema_only_no_rows` or `parsed_paper_excerpts` |
| `evidence` | At most six `{source_id, quote}` items validated against the supplied input |
| `model`, `prompt_version`, `generated_at` | Generation provenance; model can be null |
| `reason` | Null for a suggestion; otherwise a stable reason below |

Dataset input contains at most 100 stored column names, with personal headers and explicit
personal classifications excluded. It never reads a data file or sends cells, statistics,
filenames or current labels to the model. Dataset seals and declared outcomes are checked
before even a cached response (`409 NAME_SEAL_RESTRICTED`). Paper input uses up to eight
scoped parsed excerpts, each at most 4,000 characters, from the internal paper service.
Suggestions require evidence source IDs and verbatim quotes from that input. There is no
filename prettification fallback and no invented label when evidence is inadequate.

Generation failure is HTTP 200 with the original effective label and `name=null`:

- `uncertain / insufficient_evidence`: missing, generic or ungrounded evidence.
- `unavailable / model_unavailable`: no configured usable model.
- `unavailable / model_error`: model request failed.
- `unavailable / invalid_model_output`: malformed or invalid output.
- `unavailable / paper_service_unavailable`: paper excerpt service failed.
- `unavailable / worker_error`: the background worker exhausted its attempts.
- `unavailable / access_revoked`, `project_archived`, `source_unavailable`,
  `classification_changed` or `seal_restricted`: background eligibility changed.

Authorization errors keep the existing 403/404 behavior. Source readiness errors are
`409 NAME_SOURCE_NOT_READY` for papers, `409 NAME_SOURCE_UNAVAILABLE` for unsupported
dataset sources, or `409 DOCUMENT_NOT_PAPER` for a document confirmed as another type.
Archived projects remain read-only. Responses use `Cache-Control: no-store`.

## Persistence and frontend use

Suggestions are stored separately on `DatasetVersion.name_suggestion` and
`PaperIndex.name_suggestion`. Their hash and prompt version determine cache reuse.
`DatasetItem` adds `display_name` and `name_edited`; its `latest_version` adds
`name_suggestion`. `PaperItem` adds `display_name` and `name_suggestion` while retaining
its original `filename` and explicit `title`. A Documents view can join `PaperItem` to
its file by `project_file_id`.

For papers, render `display_name` directly. `name_suggestion.status` and `.name` describe
the generated candidate even when an edit takes precedence. The naming POST includes
`name_edited`; `PaperItem` list/index/reindex responses do not include that flag. When edit
metadata is needed, the existing paper profile GET exposes `edited_by` and `profile.title`;
an empty edited title is intentional. Do not infer edit status by comparing label strings.

Render `display_name` and retain the original filename/name for provenance and downloads.
Refresh the library list to see a completed background suggestion.
Do not automatically PATCH a canonical name with the suggestion. On failure retain the
original display; an explicit retry may use `refresh=true`.

For both single-file and package dataset upload forms, send `name_edited=true` if a person
manually typed the upload label; the default false allows automatic semantic display.
An explicit existing `PATCH /datasets/{dataset_id}` with `name` marks that label as edited,
even when it equals its current value. Later generation never replaces it. The migration
also protects historical renames recorded in dataset audit events. Explicit indexed paper
titles and user-edited research-profile titles take precedence over suggestions. An unedited
profile title is used when its source hash matches the current file, before a suggestion. An edited
profile title overrides the indexed title; intentionally clearing it falls back to the
original filename, without reviving an indexed title or suggestion. List, indexing,
reindexing and name-suggestion responses use this same precedence. In-flight suggestions
write only their own JSON field and do not assign canonical labels or profiles.

Backend verification uses scripted model outputs and actual uploaded fixtures to check
source scoping, persistence, privacy, seals, evidence validation, fallback and edit precedence.
It does not establish model naming quality on a live provider or frontend visual QA.
