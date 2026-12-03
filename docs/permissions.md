# Who may do what

Access is decided by role alone. There are no per-user grants, no role editor and no per-object
sharing: a user holds one platform role and at most one role in each project, and those two facts
answer every question. This describes what the code does; the enforcement is in
`services/management/src/management/access/service.py` and in `connections/service.py` beside it.

## The roles

**Platform** (`core/roles.py`)

| Role | Stored as | Who |
|---|---|---|
| `user` | no row | every account |
| `platform_admin` | a row in `user_platform_roles` | the system administrator |

A Platform Admin reaches every project without being a member of it.

**Project** (`core/roles.py`, checked against `project_memberships`)

| Role | What it is for |
|---|---|
| `project_manager` | runs the project: members, settings, archiving, abandoning a run |
| `researcher` | does the work: data, runs, stage decisions |
| `reviewer` | questions the work: reads everything, writes only comments |

## The one gate

Almost every project route goes through `require_project_access` (`access/service.py:137`), which
has three strengths:

| Call | Who passes | Who is refused |
|---|---|---|
| `require_project_access(...)` | any member, and the Platform Admin | a non-member: **404 `NOT_FOUND`** |
| `..., contribute=True` | Project Manager, Researcher | Reviewer: **403 `ROLE_REQUIRED`** |
| `..., manage=True` | Project Manager | Researcher and Reviewer: **403 `ROLE_REQUIRED`** |

A non-member is answered **404 rather than 403**, so the answer does not reveal that the project
exists.

`ensure_writable_project` (`access/service.py:165`) is the second gate on every write: an archived
project answers **409 `PROJECT_ARCHIVED`**, and no role overrides it, not the Project Manager and
not the Platform Admin.

## What each role may do

| | Manager | Researcher | Reviewer |
|---|---|---|---|
| Read the project, its datasets, runs and artifacts | yes | yes | yes |
| Read the Platform's limits that hold the project's runs (run budget, active runs, monthly tokens of one user) | yes | yes | yes |
| Read the project activity log | yes | yes | no |
| Write a comment | yes | yes | **yes** |
| Upload a dataset, import one from a connection | yes | yes | no |
| Edit a dataset | yes | yes | no |
| Delete a dataset | yes | **only one they uploaded** | no |
| Delete several datasets at once | yes | **only those they uploaded**; the rest are named as refused | no |
| Download several datasets as one zip | yes | yes | yes, while `access.reviewers_see_data` is on |
| Approve or reject a dataset (when the project asks for approval) | yes | no | no |
| Create, test or reauthorize a connection | yes | yes | no |
| Start a run, answer a stage gate, accept or send back | yes | yes | no |
| Rename or delete a connection | yes | **only one they created** | no |
| Abandon a run | yes | no | no |
| Add or remove a member, change a role, archive the project | yes | no | no |
| Leave the project (remove your own membership) | yes, unless you own it or are the last Project Manager | yes | yes |

The comment is the Reviewer's one write. That is the role: read everything, change nothing, say
what you think in a place that is recorded.

## Connections

A connection belongs to the project, not to the member who made it. Anyone in the project sees it
and may read data through it; the exception below is the only one.

Renaming and deleting are narrower: `require_owner_or_manager` (`connections/service.py:131`)
allows the member who created the connection, or a Project Manager, and answers **403
`CONNECTION_OWNER_ONLY`** to anyone else. A Researcher therefore cannot delete a connection another
Researcher set up.

### A Google account is personal

A connection of kind `google` is the member's own Google account, and `listed_for`
(`connections/service.py:110`) hides it from everyone else; `visible_connection`
(`connections/service.py:121`) answers 404 if another member names it directly.

The reason is in the grant: an account opens the member's **whole** Drive, so it is theirs alone.
What they then pick with it — a spreadsheet (`google_sheets`) or a folder (`google_drive`) — is
the project's, and every member sees those like any other connection.

## Dataset approval

A Project Manager chooses in the project settings (`sections.data.approval`) whether a dataset
must be approved before a run may use it. A project that never saved the setting uses `none`.

| `data.approval` | Who uploads | The dataset is |
|---|---|---|
| `none` (default) | anyone who may upload | `approved` at once |
| `manager` | a Project Manager | `approved` at once, decided by the uploader |
| `manager` | a Researcher | `pending` until a Project Manager approves it |

- Only a Project Manager decides (`POST .../datasets/{id}/approval`, `approve` or `reject`, with an
  optional note). A decision can be changed later. The Project Managers are told when a dataset
  becomes `pending`, and the uploader is told of the decision and its note.
- With `manager`, a new version from a Researcher (an upload or a refresh from a connection) puts an
  approved dataset back to `pending`; a Project Manager's new version leaves the status as it is.
- Only an `approved` dataset may start a run (409 `DATASET_NOT_APPROVED`). Every member who may read
  the data can still preview, download and list a `pending` or `rejected` dataset.
- Changing the setting touches no existing dataset: turning it off leaves a `pending` dataset
  pending, which a Project Manager can still approve; turning it on leaves approved ones approved.

## Known limits

- **There is no sharing switch.** A member who connects a spreadsheet cannot narrow who sees it
  afterwards; the only way back is to delete the connection. Pick the file with that in mind.
- **A role is whole.** Apart from who may delete a dataset or a connection, nothing is scoped to
  a single dataset, run or connection: a Researcher who may edit one may edit all of them.
- **A dataset a run used is kept.** No role deletes it, not a Project Manager and not a Platform
  Admin: a run must stay traceable to the data it read. A dataset nobody has run is deleted with
  its whole version history, and there is no way back.
- **One role per project.** A member cannot be a Researcher on one run and a Reviewer on another.
