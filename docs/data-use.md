# Data stewards and data-use requests

The member who uploaded a dataset is its **steward**. A member who may read the project's data can
ask to use a dataset and say why. The steward answers. When the steward is the one asking, a
Project Manager answers instead, so nobody approves their own request. If the steward has left the
project, the Project Managers answer.

An approved request is a **grant**. The Platform records grants and shows them; **it does not stop
a run**. Nothing in the run path reads them yet.

## Endpoints

All under `/projects/{project_id}/datasets/{dataset_id}`.

| Route | Who | What |
|---|---|---|
| `GET /use-grant` | any member who may read the data | The caller's own standing (`none`, `requested`, `approved`, `rejected`), the steward, and how many open requests the caller may decide |
| `GET /use-requests` | steward and Project Managers see all; others their own | The requests, newest first, with `can_decide` and `can_cancel` for the caller |
| `POST /use-requests` | any member who may read the data | Ask to use the dataset: `{"purpose": "..."}` (3 to 1000 characters). 409 `REQUEST_OPEN` or `ALREADY_GRANTED` |
| `POST /use-requests/{id}/approve`, `/reject` | the approver | Optional `{"note": "..."}`. 403 `NOT_AN_APPROVER` or `SELF_APPROVAL`, 409 `ALREADY_DECIDED` |
| `POST /use-requests/{id}/cancel` | the requester | Withdraw an open request |
| `GET /use-grants?user_id=` | any member who may read the data | The grants in force, one per user, for the run service |

Every request, approval and rejection is audited (`dataset.use_requested`, `dataset.use_approved`,
`dataset.use_rejected`) and shows in the project activity under Data.

## What the run team needs to do

To make grants count, call `GET .../use-grants?user_id=<the user starting the run>` for each
dataset the run reads, at admission, and decide what a missing grant means (refuse the run, or
warn). That is a policy choice for the run service; the Platform keeps no opinion on it.

A grant belongs to a person and a dataset, not to a dataset version, so a new version keeps it. A
person who has left the project keeps the row; check that they are still an active member.
