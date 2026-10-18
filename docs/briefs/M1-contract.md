# Brief M1: one contract package `logos_contract` (Logos contract 1.0.0)

Repo: `E:\Working\capstone\logos` (git, branch `dev`, uv workspace, one `uv.lock`). Read `AGENTS.md` first.
Do not touch anything outside this repo. Do not commit; the orchestrator commits after acceptance.
Specs (read the named sections only): `E:\Working\capstone\docs\superpowers\specs\2026-10-18-logos-monorepo-architecture-design.md`
§4.6 (versions), §5.1 (logos_contract), §10 row M1.

## Goal

Today four projects each carry a copy of the engine/PI wire contract:
- owner: `services/management/src/management/research/contracts/` (contract 1.4.0) + generated docs
  `services/management/docs/contract/` (README, schema/, examples/, pi/) via `services/management/scripts/export_contract.py`;
- copies: `stages/experiment-design/src/experiment_design/api/contract_models.py`,
  `services/principal-investigator/src/principal_investigator/contract.py`,
  `stages/idea2hypothesis/src/idea2hypothesis/api/contract/models.py` (declares "1.2.0" but its vendored
  schema/README are byte-identical to 1.4.0), plus vendored copies in `*/tests/contract/vendor/`.

Make one package and make all four import it. No behaviour change: same wire shapes, same validation
(accept/reject) behaviour on every engine, same HTTP routes.

## Do

1. Create `packages/contract` = distribution `logos-contract` version `1.0.0`, import package
   `logos_contract` (src layout, hatchling or uv_build like management). Dependencies: pydantic only.
   Content = the modules of `management/research/contracts/` (base, events, paths, pi, review, runs,
   service, `__init__`), moved (use `git mv` so history follows). Add
   `LOGOS_CONTRACT_VERSION = "1.0.0"` and keep `CONTRACT_VERSION = LOGOS_CONTRACT_VERSION` as an alias.
   `is_compatible` keeps checking the major only (major 1).
2. Export: move `export_contract.py` to `logos_contract/export.py` (`python -m logos_contract.export`,
   `--check` keeps working) writing to `packages/contract/schema/` (and `pi/`, `examples/` as today).
   Move `services/management/docs/contract/` content (README.md + generated files) under
   `packages/contract/` (README becomes the contract README; update its version line to 1.0.0 and add
   one line: "Logos contract 1.0.0 = content of the pre-Logos contract 1.4.0"). Move
   management's contract unit tests (`tests/unit/research/contracts/`) into `packages/contract/tests/`.
3. management: replace every `management.research.contracts` import in `src/`, `tests/`, `scripts/`
   with `logos_contract`. Keep `management/research/contracts/__init__.py` as a thin re-export of
   `logos_contract` (spec §9) and nothing else in that folder. Add `logos-contract` as a workspace
   dependency (`[tool.uv.sources] logos-contract = { workspace = true }`). Update management docs that
   point at `docs/contract` (README.md, AGENTS.md, `.env.example` comment, `scripts/affected_tests.py`,
   `scripts/affected-lanes.json`, `tests/unit/test_affected_tests.py`) to the new path.
4. experiment-design, principal-investigator, idea2hypothesis: import wire models, enums, constants and
   paths from `logos_contract` instead of their local copies. Delete the duplicate class definitions.
   Where an engine copy differs from management's (extra validator, `extra="forbid"` vs `ignore`, a field
   default, an engine-only class, error-code constants), do NOT silently pick one: keep engine-only
   things in the engine (e.g. a small `contract_extras.py`), and list every difference you found in your
   report with `path:line` and what you did. Memory note: management model validators are mirrored in
   engine wire models on purpose ("contract cross-field rules"); keep that validation behaviour.
   Delete `tests/contract/vendor/` in all three; tests that read vendored schema/README/examples read
   them from `packages/contract/` (one helper per project is fine).
5. Version strings: every `contract_version` that engines/PI/Platform send becomes "1.0.0" (from the
   constant). Fix `services/principal-investigator/tests/helpers.py:111` ("1.3.0") to use the constant.
6. Conformance in the package: create `logos_contract/testing/` with (a) one `FakePlatform` (merge
   `stages/experiment-design/tests/contract/fake_platform.py` and `stages/idea2hypothesis/tests/contract/fake_platform.py`;
   keep the superset of behaviour both suites use) and (b) the mandatory engine conformance checks of the
   contract README as reusable test functions that take an engine harness (client, headers,
   `create(stage_run_id, **kw)`, `wait(run_id, phase, gate=...)`). Each engine's
   `tests/contract/test_contract_suite.py` runs the shared checks with its own harness and keeps its
   engine-specific tests. PI keeps its own suite (PI conformance = schema/vendor checks today) but reads
   from the package. No test may be dropped; a test moved must still run (count them before/after).
7. Workspace wiring: add `packages/contract` tests to the Taskfile project list (`logos-contract`,
   directory `packages/contract`) and a `verify:contract` task that runs: the package tests, and the
   `tests/contract` folders of idea2hypothesis, experiment-design and principal-investigator.
   Add `logos_contract` to `.importlinter` root_packages with a contract: `logos_contract` imports no
   other logos project (forbidden: management, idea2hypothesis, experiment_design, principal_investigator).
   Run `uv lock` (only additive change expected) and `uv sync --all-packages --all-extras --all-groups`.

## Do not

- Do not change HTTP routes, response shapes, status codes or any field name.
- Do not change scientific/prompt code. Do not reformat unrelated code.
- Do not rename `idea2hypothesis` (a later step does that).
- Do not touch `deploy/`, Dockerfiles, `docs/` at repo root (except nothing), or the old repos outside logos.

## Acceptance (run and paste the last lines of each)

- `task verify:contract`
- `task test P=management`, `task test P=experiment-design`, `task test P=principal-investigator`,
  `task test P=idea2hypothesis`, `task test P=logos-contract` (each `-n 8`; run them one after another).
  Baseline counts before M1: management 1336 passed / 92 skipped (incl. contract unit tests that move);
  experiment-design 992 / 1 skipped; principal-investigator 163; idea2hypothesis 618 passed + 1 known
  flaky timeout test. Totals across projects must not drop (tests moved between projects count once).
- `uv run lint-imports`, `cd services/management && uv run lint-imports`, `uv run ruff check services stages packages`.
- `rg -n "class RunCreateRequest" stages services packages` → only `packages/contract`.
- `rg -n "tests/contract/vendor|docs/contract" services stages` → no hits in code (docs history ok).
- `uv run python -m logos_contract.export --check` passes.

## Report (to the orchestrator; ≤ 80 lines)

Files moved/created/deleted (summary), every engine-copy difference found and how resolved
(`path:line`), test counts before/after per project, exact commands and their final lines, anything
you could not do and why. Stop and report instead of guessing if something is ambiguous.
