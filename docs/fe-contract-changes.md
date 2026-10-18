# Frontend contract changes

For the `ai-research-platform-fe` team. The frontend talks only to the Platform (`services/management`,
prefix `/api/v1`). Baseline: management `origin/dev` at `07c3786` and frontend `origin/dev` at `e215116`
(2026-10-18). Every entry says what changed, why, the old and new shape, where the frontend uses it,
and what to do. Additive changes are marked "additive, optional".

Pinned by tests: `services/management/tests/contract_fe/` (fails if a route or shape the frontend uses
changes).

