# Hypothesis engine (`logos_hypothesis`)

The hypothesis engine turns a research idea into evidence-linked, falsifiable hypotheses. It runs nine
steps: scope the topic, search real literature, screen it, extract evidence cards, synthesise
research gaps, generate hypotheses, review them, check their novelty and lock the set. Every claim
points back to a stored record.

It is an engine of the `logos_engine` skeleton (`packages/engine`). The skeleton owns the run
store, the HTTP contract, the gates, the events and the delivery to the Platform. This package
holds only the steps and the research logic. See [AGENTS.md](AGENTS.md) for the development rules
and commands.

## Origin

The science of steps 1 to 8 is adapted from [AutoResearchClaw](https://github.com/aiming-lab/AutoResearchClaw)
(ARC) by Aiming Lab (MIT); the stage names and numbers of the science modules follow ARC. The
prompts, the literature provider logic, and the LLM client were extracted from ARC and cleaned up. The argument map is new. The ARC package is
never imported.

## What it does not do

* It never substitutes made-up output. If the model, a literature source or a credential is
  missing, the run fails with a clear error code; there are no template papers, scores or cards.
* Knowledge cards are built from abstracts and say so (`evidence_scope: "abstract"`); unknown fields
  are `null`.
* The novelty report is a heuristic assessment against retrieved papers, not proof of novelty.
* There are no experiment, code-generation or paper-writing steps. The engine ends at `lock`.
* It keeps no USD budget. It reports tokens by role; the Platform prices them and owns the budget.

## Steps

`src/logos_hypothesis/engine.py` is the whole flow in one file. Each step is a module in `steps/`
with `async def run(ctx, kit)`. The science it calls is in `science/`.

| Step | Science (stage number) | Output files |
| --- | --- | --- |
| `understand` | topic init (1), problem decompose (2) | `goal.json`, `problem_tree.json`, `topic_evaluation.json` |
| `search` | search strategy (3), literature collect (4) | `queries.json`, `candidates.jsonl`, `references.bib` |
| `screen` | literature screen (5) | `shortlist.jsonl`, `review.json`, `screen_meta.json` |
| `extract` | knowledge extract (6) | `cards/*.json`, `knowledge_meta.json` |
| `synthesize` | synthesis (7) | `synthesis.json` |
| `hypothesize` | hypothesis generation and debate (8) | `hypotheses.json`, `perspectives/` |
| `critique` | independent review and revision (8) | `review.json`, revised `hypotheses.json` |
| `verify` | novelty (8), argument map (9) | `novelty_report.json`, `argument_map.json`, `semantic_graph.json`, `research_canvas.json` |
| `lock` | the researcher decision applied | `hypotheses.json`, `evidence.json`, `argument_map.json` |

The engine stores each file of a step as a flat output named `sNN.<path>` (`NN` is the science
stage number; `/` becomes `__`). `workspace.py` maps these names to the `stage-NN/` layout the
science code reads and writes. Pass conditions of the science are in `pipeline/contracts.py`.

Published artifacts (schema ids from `logos_contract`): `hypothesis.hypotheses/v1` (primary),
`hypothesis.evidence/v1` and `hypothesis.argument_map/v1`. Each is validated before the first upload.

### Loops and gates

* `critique -> critique`: the independent review has blocking findings, so the set is revised and
  reviewed again, at most `review_policy.max_auto_revisions` times (default 2).
* `screen -> search`, `verify -> critique`: a researcher answer sends a
  step back (at most 3 rounds each). An exhausted loop continues and reports the gap.

| Gate | After | Modes | The researcher can |
| --- | --- | --- | --- |
| `shortlist` | `screen` | `light` | approve; drop papers (`params.dropped`); reject (`search` reruns) |
| `hypotheses` | `verify` | `light` | approve (`params.dropped`, `params.kept`); comment with findings (`critique` reruns) |

`auto` opens no gate. Both modes report quality notes as `hypothesis.advisory` activity events.

## Run

Python 3.12 or newer, from the `logos` workspace:

```bash
uv sync --package logos-hypothesis
HYPOTHESIS_SERVICE_KEY=... \
  python -m logos_hypothesis.main
```

The environment holds only the infrastructure:

| Variable | Meaning |
| --- | --- |
| `HYPOTHESIS_SERVICE_KEY` | required; the key the Platform sends as `X-Service-Key` |
| `HYPOTHESIS_RUNS_ROOT` | run directory (default `runs`) |
| `HYPOTHESIS_PORT` | port (default 8000) |

Model keys and literature keys arrive with each run (`models.stage`, `models.review`,
`integrations.semantic_scholar`, `integrations.openalex`). The engine reads no key from the
environment. Run parameters come in `inputs.params`: `case` (the settled research case; its problem
is the topic of every prompt, and its context, constraints, charter and references shape them; a
reference with a DOI is looked up and joins the candidate papers marked as given by the researcher,
a lookup that fails is a gap in `search_meta.json`) and `guidance` (at most 20 lines).

## Configure the science

There is no config file. `HypothesisSettings` (`settings.py`) lists every knob: screening
thresholds, hypothesis counts, debate rounds, stage retries, concurrency,
literature sources and limits. Every field has a default, the deployed value. An admin edits the
values through the Platform (`/api/v1/admin/engines/hypothesis/settings`); the Platform sends them
with each run and the steps read `ctx.settings`. An unknown key or a wrong value is refused. The
token cap (`stage_max_tokens`) is a setting of the engine skeleton. The model and the base URL come
from the run request, with the per-model call settings (`timeout_sec`, `max_retries`, `temperature`,
`max_tokens`) in `ModelConfig.extra`; retries and usage follow the engine client, the same as in
every engine. To add a knob, add a field with a default to `HypothesisSettings` and read
it from `ctx.settings`.

## Add a step

1. Write `steps/<name>.py` with `async def run(ctx, kit) -> StepResult`. Open a `Workspace` to
   use the stage-numbered science, or read and write outputs on `ctx` directly.
2. Add its key to `steps/__init__.py` (`ORDER`) and to `engine.py` (`steps`, plus `edges` and
   `max_loops` when it can send the run back).
3. Add a gate in `engine.py` only when a researcher decision is needed there. A gate key must
   differ from every step key, and a run has at most two `light` gates.
4. Add a flow test in `tests/flow/`.

## Tests

```bash
.venv/Scripts/python -m pytest stages/hypothesis/tests -q -n 4
```

`tests/flow/` runs the whole engine through the real HTTP app and a fake Platform
(`logos_engine.testing.EngineHarness`) with the scripted `FixtureLLM` and `FixtureLiterature`.

## License

MIT. See [LICENSE](../../LICENSE), which keeps the original Aiming Lab notice.
