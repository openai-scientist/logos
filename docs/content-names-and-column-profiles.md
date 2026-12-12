# Content names and column profiles

This contract supplements the library endpoints. Original dataset `name`, version
`original_filename`, package resource names/paths, project file `filename`, IDs and hashes
remain unchanged by name generation. No migration or deployment is implied by this document;
the backend requires Alembic revision `20261212_0138`.

## Column profiles with masking

Existing GET endpoints:

- `/api/v1/projects/{project_id}/datasets/{dataset_id}/versions/{version_id}/profile`
- `/api/v1/projects/{project_id}/datasets/{dataset_id}/versions/{version_id}/resources/{name}/profile`

Both return the existing API envelope and bounded CSV/TSV prefix profile. The response has
`masking_applied` and `classification_stored`. Each column adds:

| Field | Available column | Personal column while masking is enabled |
|---|---|---|
| `availability` | `available` | `masked` |
| `reason` | `null` | `personal_data` |
| `null_count`, `valid_count`, `distinct_count` | Actual sampled counts | `null` |
| `kind` | Existing inferred kind | `unknown` |
| `numeric` | Existing numeric summary or `null` | `null` |
| `categories` | Existing category summary | `[]` |

Display unavailable statistics as unavailable, never as zero. A column is suppressed in full
if its header is personal, an explicit personal decision applies, or any sampled cell would
be masked by the preview detector. Explicit non-personal decisions follow the same policy
as previews. No masking setting is disabled. Responses are private and non-cacheable.
The existing project/reviewer permission checks, raw-version restriction, package resource
selection and seal/declared-outcome restriction remain in force; the latter returns
`409 PROFILE_SEAL_RESTRICTED`. Sampling is still labeled by `method`, `sampled`,
`sample_rows`, `total_rows`; `integrity_verified` remains false.

## Automatic semantic display names

Call these POST endpoints automatically when their source is ready. They require an active
session, CSRF header and a contributing project role. No JSON body is needed.

- `/api/v1/projects/{project_id}/datasets/{dataset_id}/versions/{version_id}/name-suggestion`
- `/api/v1/projects/{project_id}/papers/{paper_id}/name-suggestion`

`paper_id` may be the paper index ID or its project file ID. Wait until paper status is
`searchable`, `profiling` or `ready`. Dataset sources must be active raw versions stored on
the platform. A repeated call uses the persisted result; `?refresh=true` explicitly retries
generation, including a prior unavailable result. Never poll this endpoint in a loop.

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

After an automatic call, render `display_name` and retain the original filename/name for
provenance and downloads. Refresh the library list to persist the display across reloads.
Do not automatically PATCH a canonical name with the suggestion. On failure retain the
original display; an explicit retry may use `refresh=true`.

For both single-file and package dataset upload forms, send `name_edited=true` if a person
manually typed the upload label; the default false allows automatic semantic display.
An explicit existing `PATCH /datasets/{dataset_id}` with `name` marks that label as edited,
even when it equals its current value. Later generation never replaces it. The migration
also protects historical renames recorded in dataset audit events. Explicit indexed paper
titles and user-edited research-profile titles take precedence over suggestions, including
an intentionally cleared profile title. In-flight suggestions write only their own JSON
field and do not assign canonical labels or profiles.

Backend verification uses scripted model outputs and actual uploaded fixtures to check
source scoping, persistence, privacy, seals, evidence validation, fallback and edit precedence.
It does not establish model naming quality on a live provider or frontend visual QA.
