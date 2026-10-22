# Agent and contributor guide

Instructions for coding agents and humans working in this package.

## Rules

* Never read, print or commit secrets. Model and literature keys arrive in the run request and are
  never written to disk, logs or events.
* Never add fallback or fake output in `src/`. A missing model, credential or literature result must
  end in a clear error (`LLMConfigError`, `NO_LITERATURE`, `EMPTY_SHORTLIST`, ...), not a template.
  Test doubles live only under `tests/` (`tests/fixtures/`: `FixtureLLM`, `FixtureLiterature`).
* Do not add a CLI. The HTTP app (`logos_hypothesis.main`, which calls `logos_engine.runtime.serve`) is the entry point.
* Take wire names (schema ids, event types) from `logos_contract` through `names.py`; no literals.
* Do not commit or push unless the user asks. Do not rewrite history.

## Component boundaries

| Path | Owns | Must not |
| --- | --- | --- |
| `engine.py`, `steps/` | the flow: spec, gates, one module per step | hold prompts or provider code |
| `workspace.py`, `kit.py`, `documents.py`, `names.py` | stage-file bridge, run parameters, published documents, wire names | call the model directly |
| `science/` | research logic, one module per stage | know the engine, gates or the HTTP layer |
| `pipeline/` | contract checks, gate content, stage models | contain prompts or provider code |
| `literature/` | providers, dedup, BibTeX, novelty | depend on the engine |
| `llm/` | the async adapter over `logos_engine.OpenAIClient` (retry and usage are the engine's), parsing | know which step is running |
| `prompts/` | prompt YAML and loader | contain flow logic |
| `storage/` | stage files (atomic writes come from `logos_engine.store`) | import science |
| `settings.py` | `HypothesisSettings`, the admin-editable knobs | read the environment or a file |
| `tests/` | unit, flow and contract tests and fixtures | touch the network |

No `utils/` package and no catch-all `_helpers.py`.

The run store, outbox, webhooks, recovery and token budget belong to `logos_engine` and the
Platform. Do not rebuild them here. The engine reports tokens by role (`ctx.usage`).

## Evidence rules

* Every paper has an identity and provenance (`source_records`: provider, source id, URL, time).
* Every card, gap and hypothesis references stored records (`card_id`, `paper_id`, `gap_id`,
  sub-question ids). Check references with `pipeline/contracts.py`.
* Cards are abstract-level; do not claim full-text reading. Unknown fields are `null`.
* Unscored papers are excluded with a reason; they never receive default scores.
* The novelty report is a heuristic assessment, labelled as such.
* Hypotheses need a falsification criterion that states a concrete failing observation.
* Numbers in synthesis must come from cards (the contract warns on unsupported figures).

## Commands

Run from the `logos` workspace root. Tests work offline. Use a focused test after each edit and the
full set once at the end.

```bash
uv run --package logos-hypothesis pytest stages/hypothesis/tests/flow -q        # engine flow
uv run --package logos-hypothesis pytest stages/hypothesis/tests -q -n 4 -m "not live"  # all
uv run ruff check stages/hypothesis && uv run ruff format --check stages/hypothesis
uv run lint-imports
```

## Change rules

* New science output fields need a check in `pipeline/contracts.py` and an update to the prompt in
  `prompts/stages.yaml`. Use `Findings.error` only for traceability (shape, ids, evidence refs,
  enums); content rules use `soft_error`/`expect`: retried, accepted on the last attempt and
  surfaced as a major "left unresolved" review finding.
* Literature support is a label (`evidence_support`), never a gate: an unrelated card is a major
  finding, not blocking.
* A new step: see "Add a step" in the README.
* New knobs are fields of `HypothesisSettings` in `settings.py`, with a default. The Platform
  sends them per run (admin API `/api/v1/admin/engines/hypothesis/settings`); steps read
  `ctx.settings`. No config file, no environment variable. Never add a field without a consumer.
* Prompts are packaged assets. After editing YAML, `tests/unit/test_prompts.py` must pass.
* Add a test with every change: unit tests for one component, `tests/flow/` for the engine,
  `tests/contract/` for the stage files.
* State a hard validator rule in the prompt of the step it checks.

## Dependencies

Core depends on `pyyaml`, `httpx`, `pydantic`, `logos-contract` and `logos-engine` (which brings
fastapi and uvicorn). There is no Bedrock provider. The old rule "import without the api extra" is gone: the engine is a core
dependency now. Ask before adding a dependency.

## Style

Ruff with line length 100. JSON and JSONL files are written atomically through `storage/`.
