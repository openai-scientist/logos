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

- **Left: the nine phases**, in order, each with a state and an exit checklist. The researcher
  always sees why the stage cannot go on yet.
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

## Reading the state: `GET /progress`

One call refreshes the whole screen. Call it after every turn and every write.

| Field | Use |
|---|---|
| `phases[]` | `phase` (0–8), `key`, `name` (Vietnamese label), `goal`, `state` (`not_started`, `in_progress`, `done`), `current`, `exit[]` (`key`, `text`, `met`, `hint`), plus counts per phase (below). |
| `current` | Key of the current phase. |
| `summaries[]` | What each finished phase concluded. |
| `limitations[]` | Limitations carried so far, as text lines. These end up in the handoff. |
| `questions[]` | Every candidate question, latest version (new: lets the UI list and choose them). |
| `hypotheses[]` | Every hypothesis, latest version (new). |
| `data` | What the data stage settled: `version`, `domain`, `domain_known`, `roles`, `readiness`. |

`exit[].hint` is one or two plain-English sentences saying what the researcher does next to meet the condition. Show it under every unmet condition; `text` is the rule itself and can sit behind a "details" toggle.

`exit[].met` is `true`, `false` or `null`. `null` means "cannot tell yet". Render it as a third
state, not as false.

### The nine phases and what to draw in each

| # | key | Label | Exit checks | Draw |
|---|---|---|---|---|
| 0 | `frame` | Mục tiêu, domain & đạo đức | `goal`, `domain`, `sensitive`, `ethics` | Purpose card (use, users, "if A → …", "if B → …"). A banner when `warnings` holds the same-action warning: both answers lead to the same action, so the question carries no information. The five-item ethics checklist when the study is sensitive. |
| 1 | `question` | Loại câu hỏi & đóng khung | `candidates`, `framed` | Up to **5** candidate cards: text, kind, family, unit, population, columns by role, **ceiling** and `ceiling_reasons` ("why not higher"). |
| 2 | `literature` | Tài liệu | `protocol`, `screened`, `quotes`, `appraised` | Inclusion and exclusion criteria (written before screening). A PRISMA flow from `prisma` (searches → identified → duplicates → screened → excluded by reason → included). Study cards with a checked quote, and an appraisal (design, risk of bias, fit) waiting for a person's confirmation (`unappraised`). |
| 3 | `gaps` | Gaps | `named`, `confirmed` | Gaps, each linked to the cards it cites. The researcher picks the one worth the study. |
| 4 | `theory` | Khung lý thuyết & chuỗi lập luận | `chosen` | The chosen theory and its mechanism. |
| 5 | `threats` | Đe dọa & đối thủ | `named`, `sketched`, `reviewed` | Threats and rival explanations per question. For effect questions, the **causal graph** (DAG): nodes are columns or concepts. A dashed arrow has no source yet (`unsourced`); a solid arrow links to a study card. |
| 6 | `hypotheses` | Giả thuyết | `standing` | Each hypothesis: statement, **refuted if …**, reasoning chain, prediction, SESOI, rival prediction. |
| 7 | `check` | Khả thi & phản biện | `feasible`, `critique` | The feasibility checklist per question (items `met` true, false or null, with reasons; including `order` and `outcome_checks` from the data stage's issues). The independent critique by a second model. |
| 8 | `handoff` | Người chọn & bàn giao | `chosen`, `handed` | The chosen question, a preview of the handoff, and the button. |

The counts on each phase (for example `questions`, `unframed`, `prisma`, `unappraised`,
`sketches`, `unsourced`, `data_issues`) suit badges such as "2 arrows without a source".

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
with `label`, `consequence` and `recommended`), `explanation` and `safe_default`. Show it as a
card:

- One button per option, its consequence below it, and the recommended one marked.
- A free-text box.
- Always the buttons **"Tôi không biết"** (I do not know) and **"Để hệ thống quyết"** (let the
  system decide). The safe default is shown so the person sees what that means.
- "Hỏi lại cho rõ" (ask again, clearer) and "Để sau" (later).

Answer at `POST /api/v1/projects/{p}/workspaces/{w}/sessions/{s}/approvals` with
`{decisions: [{call_id, approve: true, response, answer}]}`. `response` is one of `choose`,
`answer`, `delegate`, `clarify` or `defer`.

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
| Add a study read by hand | `POST /sources` | `title`, `doi`, `text`, `quote`, `included`, `criterion` |
| Paste a full text for a card | `POST /sources/{card}/text` | `text`, `quote` |
| Appraise or confirm an appraisal | `POST /appraisals`, `POST /appraisals/{card}/confirm` | `card`, `design`, `risk_of_bias`, `applies`, `why` |
| Write a hypothesis | `POST /hypotheses` | `question_id`, `form`, `statement`, `refuted_if`, `chain`, `prediction`, `sesoi`, `rival_prediction` |
| Record a decision at a stop | `POST /decisions` | `stop`, `subject`, `choice`, `reason`, `known` |
| Run the independent critique | `POST /critique` | none |
| Move to a phase | `GET /phase/preview`, then `POST /phase` | `to`, `summary`, `reason` |
| Stop the study with a reason | `POST /stop` | `why`, `needs[]` |
| Hand over | `POST /handoff`; read with `GET /handoff` | none |

A sixth candidate from the agent is refused (cap of 5). A person can always add one.

## The handoff document

`GET /handoff` returns the document (schema `1.0.0`). It is the stage's output, so give it a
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
| Independent review, remarks | review findings | the critique (phase 7) |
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
