# Logos monorepo

One uv workspace, one lockfile (`uv.lock`). Python >= 3.12. No remote: never push.

## Layout

```
packages/   shared libraries, no service: contract, harness, science, engine
stages/     one HTTP engine per stage: idea2hypothesis (to be split into objective + discovery),
            experiment-design; later dataset, execution, paper
services/   management (the Platform), principal-investigator (PI and Critic)
deploy/     docker-compose.dev.yml (build context: repo root)
docs/       decisions.md, progress.md, fe-contract-changes.md, history/imports.md
scripts/    workspace scripts (lock_drift.py)
```

Each project keeps its own `AGENTS.md`/`README.md`, package name and test layout.

## Import rules (`.importlinter`, checked by `task lint-imports`)

- `packages/*` never import `stages/*` or `services/*`.
- A stage never imports another stage; services and stages never import each other.
- They talk over HTTP (the engine contract). The Platform imports only `logos_contract`.
- management keeps its internal layer rules in `services/management/pyproject.toml`.

## Verify

| Command | When |
|---|---|
| `task verify:fast P=<project>` | every change: import rules + ruff + that project's tests (`-n 8`) |
| `task verify:contract` | after changing the contract, harness or an engine shell |
| `task verify:full` | after each migration step; slow, run it in the background |
| `task test P=<project> -- -k name` | targeted tests while iterating |

Projects: `management`, `principal-investigator`, `idea2hypothesis`, `experiment-design`,
`logos-contract`, `logos-harness`, `logos-science`, `logos-engine`.

## Hard rules

- Numbers never come from an LLM: only `rs`/runner code writes numbers; text uses `{{r:...}}`.
- Every hard rule stated in a prompt is also enforced by a validator (and the reverse).
- Keep every HTTP route, shape, status code and enum the frontend uses. Any change the frontend
  could notice goes into `docs/fe-contract-changes.md`.
- The original repos are read-only. History was imported with original SHAs (`docs/history/imports.md`).
