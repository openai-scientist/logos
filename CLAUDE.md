# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# LOGOS

LOGOS is an adaptive agentic research platform: from a research goal and real tables to findings, evidence and a paper.
Pipeline: Dataset → Hypothesis → Experiment Design → Execution → Writing. A stage is a research space, not a fixed checklist.
Three promises: numbers are grounded, limits are stated honestly, the researcher understands why a conclusion is strong or weak.

## Source of truth
- Code, tests and runtime behaviour outrank docs, plans, specs, memory and old reports. Verify a claim in code before relying on it; say so when you could not.
- Keep "implemented", "tested" and "empirically verified" apart. A `COMPLETED` stage or a generated manuscript is not evidence of scientific value.
- Never claim an invariant holds without an implementation and a test. A test that asserts absence needs a positive control.
- Never weaken or skip a test to get green.

## Six hard boundaries (enforced by code and tests, not prompts)
- S1 Every research number comes from a computation or a verified source; an LLM never produces a result.
- S2 Confirmation outcomes are never used or exposed before the Lock; confirmatory results stay sealed until a valid Unseal.
- S3 Private or local data never leaves its authorised environment or passes the Release Gate.
- S4 Lock, final claim and any change to data values belong to the Researcher; an automatic exception needs an explicit, verified, reversible policy.
- S5 A confirmatory result needs two independent computations; with fewer, report the real state ("computed once"), never confirmed or supported.
- S6 Keep execution status, statistical verdict and claim assessment separate; never hide failures, uncomputed results or important limits.
Add no hard gate casually; other requirements are guidance, warnings or method-conditional.

## Working principles
- Code computes, the agent reasons, the researcher decides. No hard heuristic replaces scientific reasoning without grounds.
- The harness is a frame (tools, context, feedback, recovery), not a fixed workflow; the agent picks the method.
- A failed direction → repair, adapt, replan. Descriptive, exploratory, negative and inconclusive findings are allowed. Never invent hypotheses or change standards to reach a wanted result; claim strength matches evidence.
- A finding traces back to its data, hypothesis, plan and execution. Research data lives in durable storage, never only in temp files, process memory or chat.
- Make surgical changes, fix root causes, and challenge old designs and your own.
- Provider keys stay in the Platform (`SecretBox`); an engine's run request carries only a short-lived lease for the Platform model gateway in `ModelConfig.api_key`. Keep keys and leases out of env files, logs, events and artifacts. A schema change is a new Alembic migration.
- `stages/writing` belongs to another team: do not rewrite it. The frontend repo (`ai-research-platform-fe`) is out of scope: never run or open it, and keep every HTTP route, shape, status code and enum it uses unchanged.
- Commit, push, merge and delete branches only when asked; history moves forward only. Protect worktrees and uncommitted work; destructive or irreversible actions need approval.
- Edit sources with the Edit tool, never `write_text` or heredocs: on Windows they inject CRLF, NUL and `\x08`. After any scripted edit run `rg -n "\x00|\x08"`.

## Rules by area
- Contract (`packages/contract`): `CONTRACT_VERSION` stays 1.0.0 and every change is additive. Then run `services/management/scripts/export_contract.py` and `task verify:contract`.
- Engines: a step uses only `ctx`; it never calls another engine, reads the Platform database or accepts its own result.
- Agents read data only through one view per object (`AGENT_VIEWS`).
- Runner and tables: a confirmatory computation is a `logos_tables.ops` call or a calibrated registry family; each op sets `outcome_blind`; new result keys go in `TABLE_WORDS`; the firewall is the last check before a result leaves.
- Analysis: families are tested against R reference values; raise a family's `version` (`registry/contract.py`) when its estimate changes; `packages/recompute` changes in its own commit.
- Platform (run from `services/management`): a new setting goes in `core/config.py` and `.env.example`, database secrets through `SecretBox`; a test names one literal word of each URL path it calls, so the lane selector finds it.
- Behaviour knobs are settings fields; the environment holds infrastructure only. No fake output in `src/`. Code text cites no plan, spec, task id or run number (`check_text.py`).

## Tests and evals
- A test earns its place only when it guards a contract that something outside the module depends on: S1–S6 at the real boundary; the wire contract (routes, shapes, status codes, enums, migrations, stored formats); a statistical number against a reference (R, statsmodels, scipy, a closed form, a planted truth); security or money. Nothing else gets a test.
- Default for a change: no new test. The evidence is a live run and its saved artifacts. Add a test only when the change touches one of those contracts, and then one test, at the closest real boundary, asserting structured data.
- Never assert on prose (prompt, tool description, message, report wording), source text, internal structure, call order, a mock, or timing. Write no meta test (counts, "every X is listed in Y", ratchets).
- Before you add a test, look for one that already guards the contract; add a row to its table instead of a new function. A stage keeps a few flow tests with a scripted model that check the published artifact as data, not one per branch.
- A new test must be seen red once: break the code it guards and watch it fail. A test that asserts absence has a positive control.
- Never weaken a test to get green: no skip, xfail, loosened assertion or rewritten expected value. A red test is a possible bug: read it before anything else. A test with no contract behind it is deleted whole, not rewritten; that is not weakening.
- An eval or a bench runs the real system (the agent with a model, or the real statistical code) on a task with a known answer, and scores the scientific outcome: the right population, question, method and claim strength, not one rule. A bench that scores a code arm with no model, or tests its own scoring code, does not stay. Benches and live runs are in no test tier; run them only when asked.
- Briefs for lanes and subagents carry these rules.

## Commands (repo root; uv workspace, Python 3.12)
```bash
uv sync --all-packages
task test:light        # tests that import what you changed: after every edit
task test:impact       # before a commit; test:feature before a push; test:critical before a merge
task test P=logos-execution -- -k name     # one project (P = distribution name); pytest args go after --
uv run --package logos-execution pytest -q -p no:cacheprovider stages/execution/tests/unit/<file>.py::<test>   # one test
task ruff && task lint-imports && task lanes:doctor   # a new file must be in scripts/lanes.toml; a file a test reads at run time goes in [data_deps]
```
- Run services: `task platform:up` / `platform:migrate` (needs `services/management/.env.local`); an engine: `uv run --package logos-<stage> <stage>-api` (hypothesis: `python -m logos_hypothesis.main`).
- Quick tiers skip `slow`, `db`, `live`, `bench`; `live` and `bench` run in no tier. `task e2e:run` and `task bench:*` spend real model quota: run only when asked.
- Run the tiers directly (`task test:*`): our projects take about 8 minutes in `test:critical` (the writing stage's tests add 11). Run one full tier at a time and none during a live run; the machine is short of memory.
- Commit message: `type(scope): imperative, lowercase, no final period, ≤100 chars` (type: feat fix refactor test docs ci chore; scope: one component or `harness`), body wrapped at 100, then `Contract X.Y.Z (additive | breaking).` only if the contract changed, then `Frontend impact: none.` or what the frontend can notice.

## Architecture
- Platform (`services/management`, FastAPI + Alembic) is the only service users touch: runs, gates, budget, audit, and the envelope that holds confirmatory results until unseal. Stage engines (`stages/*`) speak only HTTP and `packages/contract`. `services/oversight` is the AI PI (off by default). `services/runner` claims jobs from the Platform and computes next to the data behind an output firewall.
- Import rules (`.importlinter`): services and stages never import each other; `contract`, `engine`, `tables`, `analysis` are leaves; `logos_recompute` imports nothing from the workspace, so S5's second path shares no code with the pipeline. Management has its own layers in `services/management/pyproject.toml`.
- A stage is an `EngineSpec` built by `build_spec()` in its `engine.py`; read that file's docstring first. Common parts: `prelude.py`, `items.py`, `guards.py`, `tools/`, `review.py`, `handoff.py`.
- `packages/tables/split.py` splits rows into exploration, confirmation and reserve; `logos_contract.seal.Seal` fixes what was decided before any confirmatory number is computed.
