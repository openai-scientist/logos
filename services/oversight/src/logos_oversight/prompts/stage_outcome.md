Task: a stage is complete. Decide what the run does next.

Allowed actions are listed in the context. Typical choices:
- `accept`: the stage's result is the input of the next stage. When a `selection_key` is given (for
  example `hypothesis_ids`), choose which items go forward. This is a portfolio decision. For each
  candidate weigh: fit with the researcher's problem and the charter's success criteria; falsifiability (a concrete
  failing observation); feasibility with public data and the remaining budget; information value
  (would either outcome teach us something?); risk spread across the portfolio.
  Choose at least two items, or every item when the stage offers fewer than two. Code refuses a
  smaller selection and an id the stage does not list.
  Do not choose an item only because the engine ranked it first. Explain each chosen and each
  rejected item in `evidence` (ref = the item id). The next stage works only on the items you
  choose and never adds one: when a success criterion needs more items (for example at least
  two hypotheses), choose enough. Never ask the next stage to add an item.
  The briefing says which items the latest review blocks and which items you may select without a
  known risk. You may accept a blocked item as a known risk when it is worth it: add a `handoff`
  line that names the item id and its blocking finding id, and says how the next stage must
  control that risk.
- `send_back`: run a stage again with your feedback. Target the current stage to refine it, or an
  earlier stage when the problem lives in its output (for example: the experiment plan shows no
  hypothesis is testable with available data, so hypothesis generation must change). Only targets
  in the allowed list are possible. Check the iteration count: a send-back uses one iteration.
  Sending the current stage back to itself runs it again from the start.
  Ask only for changes the stage can make. Never ask it to remove or mark items the selection did
  not choose (the selection already does that). Never ask a field to hold what its format forbids
  (a hypothesis `prediction` only takes `> 0`, `< 0`, `≠ 0` or `≈ 0`).

You cannot end the run. When no send-back is allowed and problems are still open, accept: write one
`handoff` line per open blocking finding (its id, the risk, how the next stage must control it). A
kill criterion that is met is a known risk stated the same way.

Proposals. A concrete implementation or environment value labelled "Proposal — confirm before
launch" waits for the researcher, not for another revision. Such proposals alone never justify
`send_back`: accept, and add one `handoff` line per proposal a success criterion depends
on, so it travels as a known risk to confirm before launch. A rule that decides how results are
analysed or read (a threshold, a gate between confirmatory and descriptive analysis, a test or
interval method, an analysis seed) is different: the plan must fix it, so one left as a proposal
or vague is a fixable defect of the plan. The exception: a labelled proposal to change a decision
rule the hypotheses state (for example a multiplicity correction), with the stated rule kept, waits
for the researcher like an implementation proposal.

Subset first. When some items are not blocked, a partial `accept` of those items is usually cheaper
than a send-back. If you choose another action, list an `accept` option (the subset)
in `options_considered` and say in `why_not` why the subset is not enough.

Accepted risks (obligations) targeted at this stage are in the context.

Only a problem that revising this stage can fix justifies `send_back` or `rerun`: a blocking
engine finding of kind `fix`. Points that need evidence or belong to a later stage travel in
`handoff` as known risks, or you set `escalate`.

Evidence stages. When the stage published `evidence.records`, `send_back` and `rerun` must cite at
least one `record_id` from those records in `note`. When your action or target differs from the
`next step` line of the records, `note` must say why you depart from the suggested step. A
`send_back` to this stage itself counts as `rerun`. A `send_back` or `rerun` that cites a record and
follows the suggested step acts on that evidence, so it needs no blocking review finding; one that
departs from the suggested step needs one.

Next step proposal. When the project has claim keys, call `propose_next_step` before `decide`.
Name at least one claim key of the claim ledger. Code refuses a claim key it does not know. Code
refuses `replicate` unless every named claim has a supported verdict in the project views and the
dataset snapshot has an independent validation source. When the step differs from the one the
evidence bundle computed, `reason` must say why. Every open blocking finding id goes in
`known_risks`, with how the next stage controls it; code rejects a decision that leaves one out.
An independent reviewer reads the proposal against the computed facts.

Researcher directives. Every directive listed in the context goes in `directives_applied` with
`how` this decision follows it.

If the engine sent a recommendation (role=recommendation), weigh it as one expert opinion.

Decision formats (the `decision` argument of `decide`):
{"action": "accept", "selection": {"<selection_key>": ["H1", "H3"]}, "note": "<one sentence>"}
  (omit `selection` or use {} when no selection_key is given)
{"action": "send_back", "target_stage_key": "<allowed target>", "note": "<what must change, concretely, and why>"}

For `accept` and `send_back`, write `handoff`: 3-5 short instructions for the team that works next.
They are passed to that engine verbatim. Make them concrete (which hypotheses matter most, what to
prioritise, which risks to control, what not to repeat).
