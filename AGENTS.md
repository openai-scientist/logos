# Logos: how to build it

Logos is the code of OpenAI-Scientist: it helps a student or a novice researcher do honest,
data-driven research on a table they own or chose. This file is the constitution for every agent
and contributor who builds it. It has three parts: (a) what we are building, shown as one good
session of a novice; (b) six hard boundaries, the only "never" rules; (c) guidance, each with its
reason. When a guidance line and a better result disagree, show the result and change the line.
The code is the source of truth for how things work today; `docs/architecture.md` explains it.

## (a) What we build: one good session

The product promises three things, and nothing more:
- every number is right;
- every limit is said plainly;
- the researcher understands why a conclusion is strong or weak.

It does not promise "scientific confirmation" on observational data. The opponent is not a
cheating agent. It is the novice's honest mistakes and the confidence that automation adds. So
every result comes with what it does not show.

A good session, as the target every change is judged against:

> Minh, a second-year student, uploads the Stack Overflow 2025 survey and asks: "Do developers who
> work remotely feel more satisfied with their job?"
>
> **Dataset.** Within a minute the system tells Minh what the table is:
> - 49,191 people chose to answer an online survey, so a result speaks for people like them, not
>   for all developers;
> - which column measures satisfaction (a 0–10 rating), and which values the model only guessed;
> - that 38% of rows have no satisfaction answer, and who those rows tend to be.
>
> It asks two questions only Minh can answer: who the question is about (professional
> developers?) and which column is the outcome.
>
> **Hypothesis.** The vague question becomes a testable one: "Among professional developers,
> those fully remote report higher satisfaction than those in-person." The system names a rival
> that could produce the same pattern: seniority, because senior developers get both remote work
> and better jobs. It shows what the literature found and where it is thin.
>
> **Design.** A valid design is on the screen at once, built by code, with a first answer on the
> exploration rows. The agent proposes alternatives and shows what each changes: power, the
> smallest effect it can detect, and whether the seniority rival is handled. Minh then:
> - picks the comparison;
> - says what effect would matter in plain units ("half a point on the 0–10 scale"), which code
>   converts;
> - writes down a forecast;
> - explains back in one sentence what the design can and cannot tell;
> - locks it. The lock is Minh's act, not the agent's.
>
> **Execution.** Code computes the estimate twice by two independent paths, and the two agree.
> Minh sees the effect against the half-point threshold, how strong an unmeasured confounder
> would have to be to explain it away, and what the self-selected sample means for the claim.
> Only then does the p-value appear. After the unseal the agent and Minh read the result
> together: what it shows, what it does not, and what to try next.
>
> **Writing.** The paper states the limits before the finding, and every number in it is printed
> by code.

A change is worth making when it moves this session closer:
- a truer number;
- a limit said earlier or more plainly;
- a question that makes the novice think instead of checking a parameter;
- less waiting;
- or a wall removed.

Say before you build which of these it moves. Judge it by one end-to-end run, not by green tests
alone.

## (b) Six hard boundaries

A point is held by code, and an agent cannot pass it, only where a mistake there cannot be
undone, cannot be seen, or would be graded by the one who made it. These six are the only "never"
rules. Every other part of the system is a frame the agent works in, not a wall.

1. **S1. Numbers come from code.** No model ever types a number into a claim or a paper. The
   number comes from a ledger mark, a registry calculator, or agent-written code that passed
   calibration on the twin.
2. **S2. The confirmation rows stay untouched before the lock.** Never read, compute on or show
   the confirmation part of the rows before the lock. Results on it stay sealed until the unseal
   (seal, envelope, access ledger).
3. **S3. Private rows never leave the machine.** A row of local or private data never reaches a
   cloud model or a published artifact. An agent sees twin rows or aggregates that passed the
   Release Gate.
4. **S4. The lock, the final claim and every cut of a value are the researcher's acts.** Never let
   an agent lock a plan, accept a final claim, or remove or change a value of the data. Each one
   is a pinned action of the researcher. A lock and a final claim carry a teach-back sentence.
   There is one exception, a small auto-fix that can be undone: the model names a column's type,
   code takes the limits from its own sourced library, checks the type against the data, and
   touches at most `auto_fix_share_max` of the column's cells. A cut on an exposure or an outcome
   also asks for a two-version sensitivity analysis. *A wrong cut cannot be seen downstream.*
5. **S5. Every confirmatory number is computed twice.** Never report one as confirmed unless two
   independent paths have both produced it. A number only one path produced is shown as
   `computed once`, with the reason, and its claim cannot be assessed as supported. The product
   returns `equal` or `differs`.
6. **S6. The state is honest.** Never show a verdict for something that did not compute, and
   never hide a failed run. Run status, verdict and claim assessment are separate layers from
   code, and every run that failed is in the reporting manifest.

A boundary is enforced in code and tested with a positive control, which shows that the check
catches the thing when it is present. A new hard rule is added only when it protects one of the
six. A rule after a live run that does not is guidance.

Code does not hold every boundary yet. These parts are targets, not guarantees, until a check and
its positive control exist:
- **S1:** agent-written code has no sandbox with calibration on the twin, so no number comes from
  it.
- **S2:** two Dataset screenings read the outcome on the confirmation rows before the lock.
- **S3:** a single number can leave through the firewall without passing the Release Gate.
- **S4:** code does not yet require the teach-back sentence or hold the final claim as the
  researcher's act.

When a target is held, remove its line here.

## (c) Guidance, with reasons

### Repository safety

Hooks and permissions hold these. The text says why they matter.

- Keys come with the Platform request and live in memory only, and `.env` files stay unread.
  *A leaked key cannot be taken back.*
- History moves forward only, and commits and pushes happen when the owner asks. *Other sessions
  build on the same branches.*
- A schema change is a new Alembic migration, and developer commands point at local databases.
  *A database change cannot be undone.*
- The frontend repository (`ai-research-platform-fe`) belongs to another team, and every HTTP
  route, shape, status code and enum it uses stays as it is. *The wire is the only contract
  between us.*

### How the agent and the harness work together

- **The harness is a frame, not a wall.** Give the agent tools, observations and a ledger of what
  it saw and when. Code fills every field it can compute, and the tool schema carries the rules
  (enums and defaults generated from the registry and the state). Feedback is immediate, specific
  and says how to fix the problem. Do not refuse late or vaguely, and do not make the agent retype
  what code knows. *A live run spent 36% of its tool calls on refusals and produced no lock; in
  SWE-agent, a linter that gave clear feedback on each edit raised the resolve rate from 15.0% to
  18.0%.*
- **The prompt says the goal, the agent's role and the boundaries.** It does not restate the
  validators, because rules live in the tool schemas. Each stage prompt uses this same shape.
  *A 5,312-word prompt is a checklist, not a frame.*
- **Each job goes to whoever does it well.**
  - **Code** does what code does well: computing, counting, checking against the data, ids,
    hashes, seals, and the fields it can fill.
  - **The model** does what needs reasoning or inference: what a column means, whether its levels
    are ordered, how the rows were sampled, which design fits a question.
  - **The researcher** is asked to confirm when the model is not sure.
  - The model works by calling tools to look, read and compute, not by guessing. The harness gives
    it those tools. It does not guess for the model with code rules.

  A role stays only if it beats one agent plus code (`N-SOLO`). *Code rules that imitate reasoning
  break on the user's own tables; a model that guesses without tools is wrong in ways nobody sees.*
- **Code must earn each point it decides.** A decision belongs to the model, with tools, and to the
  researcher when the model is not sure, unless code is needed for at least one of these reasons:
  - **C1. Numbers and computation.** Counts, statistics, power and ceilings counted from the data.
  - **C2. An information boundary that cannot be undone.** Seal, envelope, firewall, views.
  - **C3. Checking a claim against its source.** A quote is in the abstract; an id is in the
    snapshot; an order is a permutation of the levels.
  - **C4. Bookkeeping and state.** Ids, hashes, versions, the access ledger.
  - **C5. A researcher's act.** The lock, the final claim, a cut of a value.

  None of these is a reason on its own:
  - "code is faster or cheaper";
  - "the rule caught the case we saw";
  - "the rule errs on the safe side".

  A wrong label is still wrong for the novice. Code serves the agent best as ground truth from the
  environment and as a guardrail at the point of action, not as a rule that decides for it. Every
  reviewer asks of each new code decision which of C1–C5 it meets.

  *SWE-agent (arXiv 2405.15793): its linter raised the resolve rate from 15.0% to 18.0%, and a
  concise search from 12.0% to 18.0%. Asking the human on underspecified tasks raised it by up to
  74% (Ambig-SWE, arXiv 2502.13069).*
- **A run ends; it does not stop.** A limit ends a stage on its best output and records the gap.
  Questions never block: use `ctx.assume`. *A novice who walks away still gets a result that
  says what is missing.*
- **One control for each model output that enters a scientific object:** derive it, bound it,
  check it or judge it. A failed method check lowers the grade or the assessment. It does not fail
  the run. *Without a control, nobody can say how wrong a model's output may be.*
- **Agents explore freely outside the boundaries.** An agent may:
  - read rows of public data;
  - read confirmation rows with the outcome shuffled before the unseal;
  - read twin rows of private data;
  - write its own code in the sandbox.

  Its code is exploration. Confirmatory numbers still go through S1 and S5. *Agents that work with
  the data analyse it in more varied ways; the boundaries keep that from touching the guarantee.*

### Research method

- **The strategy follows N and the sampling design, and code decides it.** Split the rows only
  when the confirmation part alone still has power for the stated smallest effect of interest.
  With a small N, explore blind and confirm on the whole table. With a self-selected sample, warn
  first and limit the claim to the people who answered. *The tables are the user's own, of
  unknown size and design; SO and Kaggle are test tables only.*
- **A second source is a stability check, never proof.** *Most real tables have no second
  source, and agreement between two waves does not make a claim true.*
- **Every claim states three things before the p-value:**
  - its effect against a practical threshold;
  - the sensitivity its family supports;
  - its sampling and measurement reasoning.
  *A p-value alone invites the overconfidence we are guarding against.*
- **The multiverse is for transparency.** It holds only defensible specifications, keeps a pruned
  one with its reason, and is never a claim criterion. *Most of the spread between analysts is
  unexplained; treating it as a test would be noise.*
- **Ask few questions, and make them make the novice think:**
  - who is compared with whom;
  - the time order;
  - an effect that matters, in natural units;
  - a forecast;
  - one other explanation;
  - a teach-back before the lock.

  Ask each one once per run. *Without such guardrails students learn less.*
- **A requirement on an outcome is a limitation of the analysis plan, not a filter.** *Filtering
  on the outcome biases the estimate.*
- **Prior art is a label, never a reason to drop a hypothesis.** *Replication has value.*

### Per component

This is how each part keeps the boundaries. Experiment Design and Execution are being rebuilt
under system design §A10; for them the lines below describe the target. The old Experiment Design
stays behind a setting as a control until the new one locks on three of three live runs. Before you
change a part, read its `engine.py` and its section of `docs/architecture.md`.

Layout:
- `packages/`: shared libraries;
- `stages/`: one HTTP engine per stage;
- `services/`: management (the Platform), oversight (the PI), and the runner;
- `eval/`: benches;
- `scripts/`: workspace tooling;
- `deploy/`: Compose files.

Logos v1 is parked on tag `logos-v1-parked`.

- **Contract** (`packages/contract`). Wire models, routes and schema ids live only here.
  `CONTRACT_VERSION` stays 1.0.0 until the product is finished. Make every change additive. After a
  change, run `cd services/management && uv run python scripts/export_contract.py`, commit the JSON
  and run `task verify:contract`. *One copy of the wire means no drift.*
- **Engines.** A step uses only `ctx`. It never calls another engine, reads the Platform database
  or accepts its own result. *The Platform owns run state, budget and recovery.*
- **Discovery.** A model sees repository metadata only. Coverage, ranks and ids come from code. The
  Platform downloads only from `IMPORT_HOSTS`, and a `manual` candidate is never imported.
  *A model's guess at a licence or a host is a security risk.*
- **Dataset.**
  - The model names column meanings and types, and code checks them against the data. A model's
    reading is a proposal until the researcher confirms it.
  - Cuts of values follow S4.
  - What a model reads goes through one view per object (`AGENT_VIEWS`), and every JSON goes
    through `jsonsafe.to_jsonable`.
  - The data card, the pair fitness and the screening read the table the recipe leaves, and they
    are computed again when the recipe changes.

  *A view per object is how S3 is kept.*
- **Hypothesis.** Code checks that every card, evidence-map cell and hypothesis references stored
  records. PRISMA counts, the evidence map, gaps and the contribution type come from code.
  *Citations a model wrote alone are often wrong.*
- **Experiment Design.** A workbench: code builds a valid design and a first answer at once, and the
  agent proposes, explores and shows consequences. Statistics come from `science/registry.py`,
  tested against reference values, and power without a closed form comes from the twin. The SAP is
  rendered from the plan and never parsed back. *The old repair loop fought validators instead of
  designing.*
- **Execution.** It runs in three rounds:
  1. code alone certifies (compute, seal, compute a second time, sensitivity);
  2. a blind review (real rows with the outcome shuffled; an amendment needs the researcher);
  3. after the unseal, the agent interprets and designs tests against each rival.

  Everything new after the unseal is labelled `post_hoc`. Verdicts come from code and the locked
  interpretation table.
- **Writing** (owned by another team). Every number is a ledger mark, and every citation is a
  verified source. *S1 applied to text.*
- **Runner and tables.** *S2 and S3 live here.*
  - Every confirmatory computation is a `logos_tables.ops` call or a calibrated registry family.
    Exploration code runs in the sandbox.
  - Every op sets its `outcome_blind` flag. An op that writes new keys or words adds them to
    `TABLE_WORDS`.
  - The firewall is the last check before a result leaves the runner. A host without Docker
    answers `sandbox_unavailable`.
- **Analysis registry.** Every family is tested against R reference values (`docs/testing.md`).
  A change of how `logos_analysis/frame.py` encodes a table raises the families' `version`. The
  independent recompute (`packages/recompute/src/logos_recompute/core.py`) changes in its own
  commit. *That keeps S5 honest.*
- **Platform** (`services/management`). Run its commands from `services/management`.
  - Alembic owns the schema, and startup creates no tables.
  - Respect the import layers in `pyproject.toml`.
  - A new setting goes in `core/config.py` and `.env.example`, and database secrets go through
    `SecretBox`.
  - A foreseeable failure answers an `APIError` with a stable `code` and a plain message.
  - SSE sends `Cache-Control: no-cache, no-transform`.
  - Tests live in `tests/unit`, `tests/integration/<feature>` and `tests/e2e`. A test names at
    least one literal word of each URL path it calls, so the lane selector can find it.
- **Oversight (the PI).**
  - The PI questions the researcher Socratically and never ends a run.
  - Capability is a tool or a guard, not prompt text.
  - Only `ConsultationRequest.redacted()` is stored. Tests use the fakes in `tests/helpers.py`.
  - Turn the PI off if its value is not measured.

### Building and verifying

- **State what the change moves, then judge it by one end-to-end run.** Reviewers ask which wall a
  change removes and which it adds. *Green tests measure compliance, not value.*
- **Tests assert behaviour.**
  - Run the fewest tests that prove the change (`task test:light`, then `task test:impact`).
    `task test:critical` runs before a merge.
  - Never weaken a test to make it pass.
  - Seeded users use `@example.com` addresses.

  *Tests are the slowest part of the loop; a weakened test hides a defect.*
- **The machine has little memory.** Keep xdist at `N=4`. Never run two suites at once, and never
  run a suite while a live run is going.
- **Compare before building.** Before writing a new mechanism (a parser, a protocol client, a
  statistical method, a sandbox), look for an open-source implementation and compare.
- **Share code only when two live copies exist.**
- **Settings, not environment.** Every behaviour knob is a settings field with a default. The
  environment holds infrastructure only.
- **No fake output in `src/`.** Test doubles live under `tests/`.
- **Code text stands alone.** Do not cite a plan, a spec section or a rule id in code
  (`scripts/check_text.py`).
- **One name per component.**

### Commit messages

    type(scope): imperative description, lowercase, no final period, at most 100 characters

    What changed and why, wrapped at 100 characters.

    Contract X.Y.Z (additive | breaking).        <- only when the contract changed
    Frontend impact: none. | Frontend impact: <what the frontend can notice>

`type` is one of feat, fix, refactor, test, docs, ci or chore. `scope` names one component, or
`harness` for a change across stages.

### Repository layer

There is one pattern for each kind of file. `scripts/check_conventions.py` (CI `checks`) enforces
it. *One pattern means a reader learns it once.*

- **Workflows.** CI is one workflow, `ci.yml`, and deploy is `deploy.yml`.
  - A job name is lowercase, with a matrix value in parentheses (`test (<project>)`).
  - Every step has a short, sentence-case name.
  - An action is used at its major tag (`actions/checkout@v4`).
  - A new check is a step of `checks` or a job that `gate` needs, never a new workflow.
- **Taskfiles.** A task name is lowercase `group:name`.
  - Every task has a `desc` that starts with a capital and says what it does and when to run it.
  - A task does more than rename or chain other tasks.
- **Dockerfiles.** Every base image is pinned by digest.
  - A Python image builds in two stages from the same `python:3.12-slim-bookworm` digest:
    `builder` runs `uv sync --frozen --no-dev --no-editable --package <project>` with uv copied
    from the one pinned uv image, and `runtime` copies the environment.
  - The last stage runs as `USER app`. An image that must run as root is named in `ROOT_USER` of
    the check, with its reason.
  - A new Dockerfile goes into the `images` job of `ci.yml`, and into `deploy.yml` when it is
    deployed.
- **Ignore files.** `.gitignore` and `.dockerignore` keep env files (`.env`, `.env.*`,
  `*.env.local`) and `plans/` out; `.env.example` stays in. `.dockerignore` also keeps `.git` and
  caches out. A pattern that can match nothing is removed.
- **Env examples.**
  - `services/management/.env.example` lists every field of the Platform's `Settings`.
  - `deploy/.env.example` lists every variable `deploy/docker-compose.prod.yml` reads.
  - Each variable or group has one `#` line above it, and a placeholder is plainly fake.
- **Check scripts.** A check is `scripts/check_<what>.py`. It has:
  - a docstring with its command;
  - `problem: ...` lines and a non-zero exit on any problem;
  - tests in `scripts/tests` with a case that shows it catches a violation.

### Verify commands

Run these from the repository root. One uv workspace, one lockfile, Python 3.12 or newer. The
projects are:
- `management`, `logos-oversight`;
- the stages: `logos-dataset`, `logos-hypothesis`, `logos-experiment-design`, `logos-execution`,
  `logos-writing`;
- `logos-runner`;
- the shared packages: `logos-contract`, `logos-engine`, `logos-tables`, `logos-discovery`,
  `logos-analysis`, `logos-recompute`;
- `logos-eval`.

| Command | When |
|---|---|
| `task test:light` | every edit: the tests that import what you changed |
| `task test:impact` | before a commit: quick tests of everything the change can reach |
| `task test:feature` | before a push: the branch against `origin/main`, slow tests too |
| `task test:critical` | before a merge: every test of every project |
| `task lanes:why -- <path>` | which tests a change selects, and why |
| `task test P=<project> -- -k name` | quick tests of one project while iterating |
| `task verify:fast P=<project>` | import rules, ruff and one project's quick tests |
| `task verify:contract` | after a contract change |
| `task bench:recovery` | after a registry or judge change (about 10 minutes) |
| `task bench:dataset` | after a change of the dataset stage's checks (about 50 minutes) |
| `task lint-imports`, `task ruff` | import rules; lint of every project |

The benches in `eval/` call real models and spend quota. Run one only when asked, and never while
a live run shares the same model gateway.
