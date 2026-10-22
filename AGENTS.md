# Logos monorepo

One uv workspace, one lockfile (`uv.lock`). Python >= 3.12. Commit only when asked; work on `dev`
(remote `origin` = openai-scientist/logos; `main` is the default branch). Never rewrite history.

The design in force is `E:\Working\capstone\docs\superpowers\specs\2026-10-19-monorepo-architecture-design.md`.
Every run starts from one research case (`logos_contract.case.ResearchCase`, spec §19): the researcher's intent,
problem, context, constraints, references, domains and dataset, plus the PI's charter. Every stage reads it from
`inputs.params.case`; nothing else carries the aim. A case with a dataset runs pipeline `dataset_first` = `dataset` →
`hypothesis` → `experiment_design` (experiment_design writes a statistical analysis plan, data role `analysis`;
spec §18); a case without one runs `default` = `hypothesis` → `experiment_design` (ML/SE benchmark research,
paused). The pipelines are routing, not two kinds of input. One name per
component: directory, distribution, import, `engine_key` = `stage_key`, schema and event prefix and
env prefix agree (spec §9.6).
Logos v1 (observational statistics, harness, science, objective/discovery split) is parked on tag
`logos-v1-parked`; do not rebuild it here.

## Layout

```
packages/   shared libraries, no service: contract (logos_contract), engine (logos_engine)
stages/     one HTTP engine per stage: dataset (logos_dataset), hypothesis (logos_hypothesis),
            experiment-design (logos_experiment_design)
services/   management (the Platform), oversight (logos_oversight: the AI PI; its Critic is off by default)
deploy/     docker-compose.dev.yml (build context: repo root)
eval/       logos_eval: scored benches (hypothesis cases; `python -m logos_eval.flaws`, seeded-flaw
            recall of the experiment-design critics). Uses real models; never run it while a live
            run shares the same model gateway (it causes 503s that fail the run).
docs/       fe-api-inventory.md, fe-contract-changes.md, history/imports.md
            (decisions.md, progress.md, briefs/ date from before 2026-10-19; the spec above wins)
```

Each project keeps its own `AGENTS.md`/`README.md` and test layout.

| Directory | Distribution | Import | Env prefix |
|---|---|---|---|
| `stages/dataset` | `logos-dataset` | `logos_dataset` | `DATASET_` |
| `stages/hypothesis` | `logos-hypothesis` | `logos_hypothesis` | `HYPOTHESIS_` |
| `stages/experiment-design` | `logos-experiment-design` | `logos_experiment_design` | `EXPERIMENT_DESIGN_` |
| `services/oversight` | `logos-oversight` | `logos_oversight` | `OVERSIGHT_` |
| `services/management` | `management` | `management` | (Platform settings) |
| `packages/contract`, `packages/engine` | `logos-contract`, `logos-engine` | `logos_contract`, `logos_engine` | none |

## Responsibilities

- The Platform owns run state, gates and decisions, the token budget, model keys (BYOK) and every
  researcher action. Engines have no CLI and no researcher surface of their own.
- An engine owns the science of its stage: steps, prompts, packs, its own draft → review → revise loop.
- The contract (`packages/contract`) owns wire models, routes, versions and artifact schemas between
  stages. Wire names (`stage_key`, `engine_key`, schema ids, routes) were fixed by contract 2.0.0
  (the current version is `logos_contract.base.CONTRACT_VERSION`); changing one needs a major version.
- Share code only when at least two live copies exist; align behaviour first, then extract.

## Import rules (`.importlinter`, checked by `task lint-imports`)

- `packages/*` never import `stages/*` or `services/*`.
- A stage never imports another stage; services and stages never import each other.
- They talk over HTTP (the engine contract).
- management keeps its internal layer rules in `services/management/pyproject.toml`.

## Verify

| Command | When |
|---|---|
| `task verify:fast P=<project>` | every change: import rules + ruff + that project's tests (`-n 4`, override `N=8`) |
| `task verify:contract` | after a contract change: import rules + contract, management re-export and engine `tests/contract` |
| `task verify:full` | after each migration step; slow, run it in the background |
| `task test P=<project> -- -k name` | fast lane (not `slow`, `db`, `live`) while iterating |
| `task test:all P=<project>` | every test of one project except `live`; run before a merge |

Projects: `management`, `logos-oversight`, `logos-dataset`, `logos-hypothesis`, `logos-experiment-design`,
`logos-contract`, `logos-engine`. CI (`.github/workflows/ci.yml`) runs the same checks.

## Hard rules

- Gates check traceability, not correctness (spec §17): code rejects only broken provenance or
  contract (bad shape, ids, unresolved evidence refs, invented numbers shown as sourced). Any other
  content problem is retried, then kept as a finding or known risk; it never fails a run.
- Never read, print or copy `.env` files or keys. Engines and the PI read no model or API key from the
  environment: keys come only with the Platform request. Never commit `last_run.json`.
- Numbers in plans and results come from code (calculators, runners), never from LLM text.
- Every hard rule stated in a prompt is also enforced by a validator (and the reverse).
- Keep every HTTP route, shape, status code and enum the frontend uses. Any change the frontend
  could notice goes into `docs/fe-contract-changes.md`.
- The original repos are read-only. History was imported with original SHAs (`docs/history/imports.md`).
