# AGENTS.md

How to change this repo safely. `README.md` says what the service does.

## Verify

| Check | Command |
|---|---|
| Tests (offline) | `uv run pytest -q` |
| Lint | `uv run ruff check .` |
| Format | `uv run ruff format --check .` |

## Rules

- The PI is an agent. Add capability as a **tool** (`tools.py`) or a **guard** (`guards.py`), not
  as more text pushed into the prompt. Prompts (`prompts/*.md`) state principles and decision
  formats only.
- Every rule that must never be broken (allowed actions, ids, no accept of a blocked item
  without a named known risk, an answer to every serious Critic point, every researcher
  directive cited, obligations named in the close report) is enforced in code, and a violation returns to
  the agent as an observation.
- The PI never ends a run: stage outcomes offer no `stop`. When no send-back is allowed and
  blocking findings are open, accept with one `handoff` line per open finding (enforced in
  `guards.py`; management `pi/apply.py` escalates otherwise).
- Never store, log or return model keys. `ConsultationRequest.redacted()` is what is stored.
  Trace summaries are one line and never contain artifact content.
- Wire models come from `logos_contract` (`packages/contract`, models in `logos_contract.pi`).
  Do not define wire models here. PI-only rules over them live in `request_rules.py`.
  A wire change starts in `packages/contract`.
- Tests never touch the network: use `tests/helpers.py` (`ScriptedLLM`, `FakePlatform`,
  `FakeWeb`).
- Do not commit or push unless the user asks.
