# Question stage: frontend handoff

The idea of the Hypothesis ("question") stage and what the frontend can build on now. The stage is
for a researcher new to research. An agent proposes, code checks, and the person decides at a
few stops. The stage ends in one handoff document for the design stage.

All routes are under `/api/v1/projects/{project_id}/workspaces/{workspace_id}/question`. The
Workspace has kind `question`. Responses use the platform's `{success, data}` envelope. Every
POST needs the session cookie and the CSRF token, like other workspace routes. When the core
refuses a write, the route answers `422 QUESTION_REFUSED`, and its message says what is
missing. Show that message as it is.

## The idea in one screen

- **Left: the phases** (`GET .../phases`): context, question, literature, synthesis,
  hypothesis, critique, done in order. Each shows its state, its
  outputs and an exit checklist with the minimum marked. The next phase opens once the minimum
  of the current one holds (`ready`); the researcher always sees what is missing.
- **Middle: the conversation** with the agent (the workspace session). Its questions to the
  researcher arrive as cards with options.
- **Right: what the record holds now**: purpose, candidate questions, studies, gaps, causal
  graph, hypotheses, feasibility, critique.
- **Bottom: "Bàn giao"** (hand over), which is enabled only when the handoff phase can be handed.

Three principles to keep visible:

1. **The person decides.** The agent proposes; a question counts only once a person chooses it.
   "Tôi không biết" (I do not know) is always a valid answer. It is kept as not known, never
   replaced by a guess.
2. **Code checks, the model does not.** Ceilings, quotes, cycles in a graph, the cap of five
   candidates, and feasibility are computed. Show their reasons; do not rephrase them.
3. **Everything has an origin.** Each item says who made it (`by`, `proposed_by`, `chosen_by`)
   and which version it is. Show "AI đề xuất" (AI proposed) and "bạn chọn" (you chose) apart.

## Reading the state

Two calls refresh the screen; make both after every turn and every write.

**The phases: `GET /api/v1/projects/{p}/workspaces/{w}/phases`.** The platform serves them, the
same way for every kind of Workspace (the data Workspace uses the same route and shape). The
response names everything to draw, so the frontend hard-codes no phase:

| Field | Use |
|---|---|
| `phases[]` | `phase` (index), `key`, `name`, `value` (why the phase matters), `roles` (`code`, `agent`, `researcher`: who does what), `outputs[]` (`key`, `name`, `what`, `made`, `derived`), `state` (`not_started`, `in_progress`, `done`, `not_applicable`; a phase after the current one is always `not_started`, a phase moved past is `done`), `decision` (`complete`, `open`, `blocked`, `not_applicable`), `ready` (its minimum holds: the move to the next phase is allowed), `tools` (the agent tools that write its outputs), `why_not`, `current`, `exit[]`, `work[]`, plus the phase's counts. |
| `exit[]` | `key`, `output`, `text` (the rule), `state` (`pass`, `fail`, `unknown`, `na`), `met`, `why`, `evidence`, `hint`, `integrity`, `minimum` (the phase cannot be left forward without it). Show `hint` under each unmet condition and mark the minimum; `unknown` is "cannot tell yet": render it as its own state, never as a fail or a pass. |
| `work[]` | The work left in the phase, worked out by code: `text`, `tool`, `ids`. |
| `current` | The key of the current phase. |
| `summaries[]` | What each move left: `phase`, `text`, `open`, `carried`, `by`. |
| `limitations[]` | The conditions past the minimum still carried from the last move forward out of each phase; they reach the handoff. A condition met after going back is no longer carried. |

A phase that does not apply (a study whose questions hold no hypothesis) has state
`not_applicable` and says why in `why_not`.

**The stage's own state: `GET .../question/progress`.** `questions[]`, `hypotheses[]` (latest
versions) and `data` (what the data stage settled: `version`, `domain`, `domain_known`,
`roles`, `readiness`).

**The evidence: `GET .../question/evidence`.** Every claim of the Workspace with what it rests
on: `entries[]` (`id`, `type`, `verification`, …), `counts` and `limitations` (including those
inherited from the pinned data handoff). Filters: `type`, `verification`, `stale`.

## The research canvas: `GET /canvas`

The same shape the run screen's map scene reads (`MapContent` in `lib/run-stream/contract.ts`),
so `map-scene.tsx` (the layered discourse graph and the nine-piece research canvas) can show the
new stage as it is:

```json
{"stage": "map", "nodes": [...], "edges": [...], "pieces": [...]}
```

- `nodes[]`: `id`, `type`, `code`, `label`, `text`, `stage` (2), plus `origin`, `source`, `facts`
  when there are any. A kept study with a checked quote is a `claim` (`origin: "literature"`,
  `C1`…); a gap is a `gap` (`G1`…); a question is a `question` (`Q1`…, facts: ceiling, chosen by);
  a hypothesis is a `hypothesis` (`H1`…, facts: refuted if, form, SESOI).
- `edges[]`: `id`, `from`, `to`, `relation`, `status`, `rationale`, `provenance`. Claim
  `substantiates` gap; claim `provides_rationale_for` hypothesis (`polarity: "supports"`); the
  chosen gap `motivates` the chosen question; hypothesis `proposes_answer_to` its question.
  These are all `stated`. Hypothesis `addresses` gap is `derived`.
- `pieces[]`: the nine ids in order (`puzzle`, `audience`, `question`, `theory`, `setting`,
  `design`, `findings`, `contributions`, `boundaries`), each with `items[]` (`text`, `refs`),
  `status` (`filled` or `pending`) and `note`. `design` and `findings` stay `pending` in this
  stage. `contributions` holds "if A …" and "if B …" from the purpose, with the same-action
  warning as its `note`.

## The researcher's stops (agent questions)

The agent asks through the session's approval flow. An `approval.requested` event whose tool
is `ask_researcher` carries `stop`, `subject`, `question`, `kind`, `context`, `options[]` (each
with `label`, `consequence` and `recommended`), `explanation` and an optional `detail` (the
question explained in plain words: what is asked, why it matters, what each option changes).
Show it as a card:

- One button per option, its consequence below it, and the recommended one marked: it is the
  safe default, what applies while the question is not answered.
- "Other": a free-text box for the person's own words, "Tôi không biết" (I do not know) too.
  There is no "let the system decide" button.
- `detail`, when present, behind an expandable "Giải thích chi tiết".
- "Hỏi lại cho rõ" (ask again, clearer) and "Để sau" (later).

Answer at `POST /api/v1/projects/{p}/workspaces/{w}/sessions/{s}/approvals` with
`{decisions: [{call_id, approve: true, response, answer}]}`. `response` is one of `choose`,
`answer`, `clarify` or `defer`; `delegate` is refused (422). Older Study Records may still hold a
question handed to the system: show it as an answer from the past.

The stops are `goal`, `domain`, `sensitive`, `ethics` (subject = checklist item), `ethics_review`,
`attribute`, `gap`, `theory`, `rivals` and `row_order`. `row_order` asks whether the row order
means time, when the data stage found drift or change points.

## What the researcher can do directly

| Action | Route | Body |
|---|---|---|
| State the purpose | `POST /purpose` | `use`, `users`, `if_a`, `if_b`, `same_action` |
| Add or edit a question | `POST /questions` | `text`, `kind`, `family`, `unit`, `population`, `targets`, `why_it_matters` |
| Choose the main question | `POST /questions/{id}/choose` | `reason` |
| Name threats and rivals | `POST /questions/{id}/threats` | `threats[]`, `rivals[]` |
| Draw or redraw the DAG | `POST /questions/{id}/sketch` | `edges[]` of `{cause, effect, source}` (acyclic, at most 60) |
| Write the literature protocol | `POST /protocol` | `include[]`, `exclude[]`, `queries[]`, `reason` |
| Add a study read by hand | `POST /sources` | `title`, `doi`, `text`, `quote`, `included`, `criterion`, `reason`, `doc_type`, `stance` (`supports`, `against`, `mixed`, `neutral`) |
| Paste a full text for a card | `POST /sources/{card}/text` | `text`, `quote` |
| Appraise or confirm an appraisal | `POST /appraisals`, `POST /appraisals/{card}/confirm` | `card`, `design`, `risk_of_bias`, `applies`, `why` |
| Write a hypothesis | `POST /hypotheses` | `question_id`, `form`, `statement`, `refuted_if`, `chain`, `prediction`, `sesoi`, `rival_prediction` |
| Record a decision at a stop | `POST /decisions` | `stop`, `subject`, `choice`, `reason`, `known` |
| Run the independent critique | `POST /critique` | none |
| Move to a phase | `GET .../workspaces/{w}/phases/preview?to=`, then `POST .../workspaces/{w}/phases` (platform routes; `409 RECORD_MOVED` when the record changed since it was read: read again; `422 PHASE_REFUSED` with what is missing when the minimum is open or the move skips a phase) | `to` (the next phase, or an earlier one), `summary`, `reason` (needed to go back) |
| Give the Research Intake | `POST /intake` | `problem`, `documents[]` (sha256), `papers[]` (DOI or title), `scope` |
| Answer an objection of the critique | `POST /objections/{number}/answer` | `outcome` (`fixed`, `limitation`, `disagree`), `why` |
| Stop the study with a reason | `POST /stop` | `why`, `needs[]` |
| Hand over | `POST /handoff`; read with `GET /handoff` | none |

A sixth candidate from the agent is refused (cap of 5). A person can always add one.

## The handoff document

`GET /handoff` returns the document (schema `1.0.0`; cards carry `doc_type` and `stance`, gaps `scope`, and the document `critique` with each objection's answer and `intake`). It is the stage's output, so give it a
readable page:

- `outcome`: `handed` (with `question`) or `stopped` (with `stopped`: why and what is needed).
- `question`: the chosen question with `ceiling`, `ceiling_reasons`, `threats`, `rivals`,
  `measurement_validity`, `feasibility[]`, `dag[]`, `chosen_by` and `done_when`.
- `hypotheses[]`: statement, `refuted_if`, chain, prediction, SESOI.
- `purpose`, `ethics`, `evidence` (cited cards), `considered[]` (questions weighed and why
  they were dropped), `requests_back[]` (what goes back to the data stage), `limitations[]`
  (including what the data stage found), and `data_version`.

## Relation to the current run screen

The current Hypothesis screen (run steps 2.1 Search to 2.5 Hypothesize,
`run-studio/scenes/hypothesize-scene.tsx` and `logos-hypothesis-artifacts.tsx`) reads the run
stream and the run's artifacts. The question Workspace writes neither: it keeps a Study Record
and serves it at `/question/*`, and the frontend calls no `/question/*` route yet. So the old
screen keeps working as it is, and it never shows the new stage. The new stage needs its own
data hooks.

Components worth reusing, with the field that feeds them:

| Current component | Current field | New field |
|---|---|---|
| Hypothesis card, "Claim" | `statement` | `hypotheses[].statement` |
| `FalsifyLine`, "Wrong if" | `falsify` | `hypotheses[].refuted_if`, `sesoi` |
| "Why it should hold" | `rationale` | `hypotheses[].reasoning`, `chain` |
| "Why it's new", gap chip "fills G1" | `novelty`, gap | the gap (phase 3) and its cited cards |
| `CitedText` / `cite.tsx` | citations | source card ids (`sourcecard-…`) |
| Independent review, remarks | review findings | the critique (phase 6) |
| "Your choice" / "In the set" | kept set | `POST /questions/{id}/choose`, `chosen_by` |
| Step rail on the right | run steps | `phases[]` with `exit[]` |
| `map-scene.tsx` (layers and research canvas) | `map` content from the run stream | `GET /canvas`, same shape |

## Suggested build order

1. Phase rail plus exit checklist from `/progress` (read-only). This alone shows a novice where
   they are and why.
2. Stop cards for `ask_researcher`, including "Tôi không biết".
3. Candidate questions with ceiling and reasons, and "choose".
4. Purpose card with the same-action warning.
5. Literature: protocol, PRISMA flow, study cards, appraisal confirm.
6. DAG view (a read-only graph first, editing later).
7. Hypothesis, feasibility and critique panels.
8. Handoff page.

## Status

- On branch `feat/question-core`. `questions[]` and `hypotheses[]` in `/progress`, and
  `GET /canvas`, are new and not committed yet.
- The agent's tool results were withheld by the disclosure check until today's fix
  (uncommitted). Before it, a live agent could not see the researcher's answers. Build against
  the routes and the event shapes above; live agent behaviour is being benchmarked now.
