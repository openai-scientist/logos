# Known limits

What the current code does not do, or does only in part. Each limit says what a user can notice,
why it holds, what the code does about it, and the component that owns it. The code is the
reference: a change that removes a limit removes its entry here too.

## Contents

1. [Science](#science): unmeasured confounding, the timing of an adjustment column, the negative
   control, the two computations of an estimate, a claim computed once and what the writing stage
   reads, records from before the split digest, two
   dataset screens that read the outcome on every row, screening time on a wide survey table
2. [Writing](#writing): `equivalent` and `trivial` verdicts, raw markup and an empty reference list
3. [Questions to the researcher](#questions-to-the-researcher): an agent note hidden for its code
   words
4. [Platform and deploy](#platform-and-deploy): run limits, the queue of an engine, DNS rebinding,
   account deletion, the deploy smoke test
5. [Evaluation](#evaluation): no comparison with other systems

## Science

### Unmeasured confounding

- **What you notice.** A verdict on an association or a causal claim from observational data can
  be wrong although every check passed: a confounder that the table does not hold can make the
  exposure look related to the outcome, or hide a relation.
- **Why it holds.** Code adjusts only for columns the table has. No method on one observational
  table rules out a confounder it does not measure.
- **What code does.** It discloses. Each main verdict of an association or causal claim carries a
  confounding sensitivity block, computed from the released result:
  - for a linear regression, the robustness value of Cinelli and Hazlett (2020), with the bound of
    each measured covariate as a benchmark;
  - for a linear or logistic regression that adjusts for covariates, the observed-covariate E-value
    of each covariate (McGowan and Greevy, 2020), from a refit without that covariate;
  - each part that cannot be computed says why (`not_computed` with its reason).

  A causal claim also gets the E-value of VanderWeele and Ding (2017). No verdict and no flag reads
  these numbers. A causal claim whose robustness value is not larger than the bound of its
  strongest covariate loses one grade point (fragile identification). A logistic regression has no
  robustness value, so its identification reads `not_assessed` and a causal claim fitted by
  logistic regression never loses that point. A program that adjusts for no covariate has no
  benchmark.
- **Owner.** `execution` (the block, the identification and the grade); `analysis` (the formulas
  in `logos_analysis/sensitivity.py` and `confounding.py`).

### The timing of an adjustment column

- **What you notice.** The plan can adjust for a column that the exposure itself changed, or leave
  out a real confounder, when nobody knows which came first. A `supported` verdict can then come
  back withheld, with the planned word kept beside it.
- **Why it holds.** Data cannot tell a confounder from a mediator, a collider or a proxy. Only the
  researcher knows when each column was recorded, unless the data file or a codebook dates it.
- **What code does.** Experiment design asks the researcher one question over the undated columns
  whose relation with the exposure passed the screen, strongest first. Each column takes one word:
  `before`, `changed` or `unknown`. A column left out reads `unknown`. A model's reply confirms
  nothing. For each column whose timing stays unconfirmed (answered `unknown`, no researcher
  answered, or ranked below the limit of the question), code keeps the default, adds a comparison
  fork that moves only that column into or out of the planned set, and the plan states that its
  timing is not confirmed (`tools/timing.py`). In execution, the claim of a `supported` or
  `equivalent` main verdict is withheld when that fork reaches another verdict: the verdict stays
  the word of the locked table, the claim assessment is `invalid` with the code `timing`,
  `timing_withheld` names the strongest word the claim can carry and its reason names the
  columns. The fork itself can adjust for a mediator or a collider, so the claim of a real effect
  can be withheld when the researcher leaves the timing unconfirmed.
- **Owner.** `experiment-design` (the question and the forks); `execution` (the withheld claim).

### The negative control

- **What you notice.** The negative control of a hypothesis, or the lack of one, is the agent's
  choice. Another run on the same inputs can pick another column, or none.
- **Why it holds.** That a column should not depend on the exposure is a claim about the
  mechanism. The dictionary does not hold it, so code cannot pick the column.
- **What code does.** It refuses a key, an outcome, a near copy of an outcome, the exposure, a
  column of the adjustment set, a known cause of the exposure (dated before it and related to it)
  and a column the exposure screen could not test (`tools/robustness.py`). A control needs a
  written mechanism. No control needs a `none_reason`; code writes it when no column qualifies,
  but the agent may also give one while a column qualifies. In execution, a control associated
  with the exposure at the plan's alpha raises `negative_control_associated`: the grade loses a
  point and the next step becomes `revise_plan`.
- **Owner.** `experiment-design` (the choice and its checks); `execution` (the flag).

### The two computations of an estimate

- **What you notice.** A main result with the label `equal` was computed twice, and both
  computations fit the model with statsmodels. A defect of statsmodels would give the same wrong
  number twice, and the second computation would not see it. A table that goes through the runner
  is computed once for now: the second path needs the file, which the runner does not send.
- **Why it holds.** The second computation (`packages/recompute`) is independent of the first in
  its own code: it imports no other package of the workspace, rebuilds the rows from the raw file
  and fits the model itself. It still calls the same fitting library for the fit.
- **What code does.** Nothing separates the library. The two paths share no project code
  (import-linter enforces it), and the reference tests of the registry compare the first path with
  R values. A result whose second computation did not run (`unproven`) is not confirmed: its claim
  assessment is `inconclusive` with the code `not_computed`, and the student report lists it under
  "Computed once".
- **Owner.** `execution` (the second computation of each main estimate); `analysis` (the first).

### A claim computed once, and what the writing stage reads

- **What you notice.** A claim whose second computation did not run is `inconclusive` in the
  execution stage, and its result package says so (`assessment` and `second_path` beside the
  verdict). The writing stage does not read those fields yet, so it can still write that claim by
  its verdict, which is `supported`.
- **Why it holds.** Until Writing reads `assessment`, its input step takes only the verdict of the
  second layer. Reading the new fields changes the input of Writing, which belongs to the writing
  team.
- **What code does.** The package carries the fields for each hypothesis, with the researcher's
  acceptance of the claim (`claim_acceptance`). Reading them is the first blocking task of the
  Writing wave (W9); nothing in the writing stage changes before it.
- **Owner.** The writing team (the input step); `execution` (the fields).

### Records from before the split digest

- **What you notice.** On a project with runs made before records carried the split digest, a
  later run treats the rows those runs tested as fresh. The noise bar of a subgroup scan and the
  family of a reserve or redesign test count fewer earlier tests than took place.
- **Why it holds.** An earlier test counts only when its record names the snapshot and the split
  digest of the current lock. A record written before the digest existed has no rows value, so it
  matches no lock.
- **What code does.** Nothing marks such a run. The PI's e-value ledger skips a record whose
  evidence rows are missing or name no file, so the record adds no evidence and claims no file for
  its run.
- **Owner.** `execution` (the counts of earlier tests); `oversight` (the ledger); `management`
  (the project record).

### Two dataset screens read the outcome on every row

- **What you notice.** Nothing in a run. The confirmatory test of a hypothesis may run on rows whose
  outcome already informed which columns were flagged, so its error rate is not held as strictly
  as a test on untouched rows.
- **Why it holds.** The dataset stage screens the whole table, confirmation rows included, for a
  column that leaks the outcome (`leakage`) and for a column whose order with the outcome is not
  confirmed (`order_unconfirmed`). Only column names leave these checks, never an estimate, but
  those names reach the pair fitness and the choices of later steps.
- **What code does.** It keeps the estimates inside the screening and publishes only the pairs of
  names. No split mask limits these two checks yet.
- **Owner.** `dataset` (`screen.py`); `tables` (`screening/registry.py`).

### Screening time on a wide survey table

- **What you notice.** On a survey of about 50,000 rows and 170 columns, each screening of the
  dataset stage takes about one minute, most of it in the model of missing answers.
- **Why it holds.** That check fits one logistic model per column with missing cells. Columns that
  repeat each other make many of its steps fall back to a least-squares solve. The fits already
  run in parallel, and more threads do not make them faster.
- **What code does.** It runs the fits on `screening_threads` threads with one BLAS thread each, so
  the result does not depend on the number of threads.
- **Owner.** `tables` (`screening/completeness.py`).

## Writing

### `equivalent` and `trivial` verdicts end the writing run

- **What you notice.** A writing run on a result package with an `equivalent` or a `trivial`
  verdict fails with `ENGINE_ERROR` and the message `KeyError: 'equivalent'` (or `'trivial'`).
- **Why it holds.** The step that labels each statement of the paper with its type and status
  (`steps/axis.py`) turns a verdict into a status through a table that holds only `supported`,
  `not_shown` and `contradicted`.
- **What code does.** Nothing yet: the engine records the error and ends the run as failed.
- **Owner.** The writing team.

### Raw markup and an empty reference list

- **What you notice.** A paper can carry markup that a model typed into a paragraph, such as HTML
  tags or LaTeX commands. A paper can have no references at all.
- **Why it holds.** No check of the writing stage rejects markup in model text. A research case
  without references gives the paper nothing to cite.
- **What code does.** The Markdown files print the text as typed. The LaTeX render escapes the
  special characters and turns Markdown emphasis and code into LaTeX; text between dollar signs
  passes as written. A case with no references records the gap "the case lists no references, so
  the paper cites none", and the stage goes on.
- **Owner.** The writing team.

### A plan kept with a hard rule failing is approved on the researcher's word

- **What you notice.** At the paragraph or sentence checkpoint (P4, P5) the way built can fail a
  hard rule. The gate says so and says what each answer does. Keeping it approves it, so the
  draft is written from a plan that a hard rule still finds fault with.
- **Why it holds.** A draft is written only from an approved plan (`unapproved_plan`), and a
  failing hard rule used to leave the checkpoint unapproved even when the researcher kept it, so
  the run failed with `CHECKPOINT_UNAPPROVED`. A written section (`S:*`) still stays unapproved
  while a hard rule of it fails.
- **What code does.** `GateState.json` keeps `h_failed` and `accepted_hard` for the checkpoint,
  and the approval ledger keeps `accepted_hard` on the approve entry. The paper's open-checkpoint
  list does not name it, since it is approved.
- **Owner.** The writing team.

## Questions to the researcher

### An agent note hidden for its code words

- **What you notice.** A question that asks you to finish an item the run could not repair can
  say only: "The notes of the run use terms of the code, so they are not shown here; the log keeps
  them."
- **Why it holds.** The question shows what the agent reported, or else what the check found, only
  when the text holds no word of the code. When both hold such words, neither is shown, so that the
  question never asks you to read code names.
- **What code does.** The notes and the tools tried stay in the run log and the journal. The item
  is always asked, at every preset: the run never settles it alone (`harness/actions.py`).
- **Owner.** `engine`.

## Platform and deploy

### Run limits under concurrent requests and after an accept

- **What you notice.** A user can have more runs in progress than `max_active_runs_per_user`
  allows, and the Platform more than `max_active_runs_total`.
- **Why it holds.** Two paths pass the count:
  - `POST /runs` counts the runs in progress and reserves nothing. The lock it takes covers one
    project, so two requests in different projects at the same moment can both pass.
  - A run waiting for its researcher's review does not count, so that unfinished runs do not lock
    a student out. Accepting a stage (`POST .../accept`) starts the next stage without checking
    the run limits, so a user who holds several runs at review and accepts each one goes over the
    limit.
- **What code does.** `POST /runs` answers 409 `USER_RUN_LIMIT` or `PLATFORM_RUN_LIMIT` once the
  count is reached. After an accept, the slots of each engine still hold (see the next entry), and
  a stage that starts still stops its run when the project budget or the Platform's monthly tokens
  are spent. The user's own monthly token limit is checked only when a run starts and when its
  budget is raised.
- **Owner.** `management` (`research/project_budget.py`).

### The queue of an engine

- **What you notice.** A stage can stay `PENDING` while its run reads `running`. Nothing shows its
  place in line or when it will start.
- **Why it holds.** Each engine runs at most `max_active_runs_per_engine` stages at once (3 by
  default; a stage at a researcher gate holds no slot). A stage that finds the engine full waits.
  Code then counts the stages running on the engine plus the waiting stages created before it (the
  stages ahead of it), and starts the stage only when that sum is below the limit. No route
  returns that count.
- **What code does.** The watchdog sweep starts waiting stages in the order they were created once
  a slot opens. The count reads committed rows without a lock, so two starts in different projects
  at the same moment can both take the last free slot, and the engine then runs one stage more
  than the limit.
- **Owner.** `management` (`research/orchestrator.py`).

### DNS rebinding on dataset downloads

- **What you notice.** Nothing in normal use. The risk is that the name of a dataset host resolves
  to a public address when code checks it and to a private one when the connection is made, so the
  Platform sends a request into its own network.
- **Why it holds.** Resolving a name and connecting to it are two steps, and whoever controls the
  name's DNS can answer differently each time.
- **What code does.** The Platform imports only from the hosts of `IMPORT_HOSTS`, over https on
  port 443. Another host, reached by a redirect, is taken only when every address it resolves to
  is public; this is checked before each request, redirects included. After each response, before
  any byte of the body is read, code checks the address actually connected to and refuses a
  private one. What remains open:
  - the check after the response comes after the request was sent, so a rebound name still
    receives one request from the Platform;
  - behind an https proxy that check is skipped, and only the check before the request holds;
  - a host of `IMPORT_HOSTS` is trusted by name and not resolved by code;
  - the ranged reads of discovery (the first line of a csv file, the listing of a zip) check the
    address before each request only.
- **Owner.** `management` (`research/jobs/dataset_import.py`); `discovery`
  (`logos_discovery/pipeline.py`).

### Deleting an account keeps rows

- **What you notice.** After you delete your account, what you added to other people's projects
  stays there, shown as "Deleted user", and the audit log keeps your user id.
- **Why it holds.** Those rows point at your user id and belong to projects that other people own.
  Removing them would break their records.
- **What code does.** `DELETE /auth/me` answers 409 `ACCOUNT_OWNS_PROJECTS` while you own a project
  and 409 `LAST_PLATFORM_ADMIN` for the last admin. Otherwise it deletes your sessions, sign-in
  codes, platform role, Google grants, memberships, notices and notice preferences, revokes the
  runners you registered, and blanks the user row: email, name, picture and Google link. Text you
  typed stays as typed, so a note that names you still names you. `docs/privacy.md` says the same
  to users.
- **Owner.** `management` (`identity/router/auth.py`).

### The deploy smoke test

- **What you notice.** A deploy that passes the smoke test can still fail past the front door of
  the API, and a pass may come from the old stack.
- **Why it holds.** `deploy/smoke.sh` runs on the GitHub runner, outside the stack. It sees only
  the public address, so it cannot tell which image answers. It waits a fixed settle time (30
  seconds by default) before its first probe and trusts that the old stack is gone by then.
- **What code does.** The test passes when `GET /api/v1/health/ready` answers 200 (the database,
  the local store and the disk; R2 is not called) and `GET /api/v1/system/features` answers 200,
  401 or 403, within `SMOKE_TIMEOUT` (300 seconds by default). Otherwise it pins the previous image
  tag and redeploys; without a saved previous tag it cannot roll back and says so. It does not
  check the engines, the runner, the AI PI, the model gateway, a sign-in or a run.
- **Owner.** `deploy` (the smoke script and the Deploy workflow).

## Evaluation

### No comparison with other systems

- **What you notice.** No result says that Logos does better, or no worse, than a coding agent or
  another research system on the same table.
- **Why it holds.** The comparison bench exists: `eval/src/logos_eval/rival` runs a coding agent on
  the same model and `eval/src/logos_eval/bench` scores both arms on one answer shape. It has not
  been run on the release candidate, and no result of it is published.
- **What code does.** Nothing in the product claims a comparison.
- **Owner.** `eval`.
