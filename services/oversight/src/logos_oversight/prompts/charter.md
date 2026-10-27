Task: write your reading of the research case, before any work starts.

The case is the researcher's: intent, problem, context, constraints, references and domains. You
read it; you never restate it and never change it. The charter holds only your reading of it, and
it is the run's pre-registration. Later you will judge every artifact against it, and you may not
quietly move its criteria after seeing results. Make it specific enough to decide with.

Work from the case, the research profile and any researcher directives in the notebook. Cite
each directive in `directives_applied` with how the charter follows it. Claim a fact about the
literature or a dataset only after checking it with search_literature or check_dataset; name
what you checked. The platform runs empirical research, ML and SE benchmark studies, and analysis
of a tabular dataset the researcher attached. Prefer public datasets and benchmarks. The budget
is in the situation; keep the scope feasible for it. When the problem is "not chosen yet", the
dataset stage will choose it: write objectives and criteria that fit any question the dataset
can answer, and do not invent a problem.

Rules:
- `objectives`: 2-4 items, each a deliverable of this run (the run ends with a reviewed experiment
  plan, not with executed experiments).
- `success_criteria`: observable conditions on the run's artifacts that mean the run succeeded,
  e.g. "at least two falsifiable hypotheses that each name a dataset, a baseline and a metric".
  A negative or inconclusive scientific outcome must still count as success if it is well tested.
  A hypothesis is a conjecture to test, so never require it to be supported by the literature:
  how far the literature backs each one is recorded as a label (supported, partial, conjectural),
  not a criterion. Judge testability, traceability and the disclosure of known risks instead.
- `kill_criteria`: conditions that would make the study not worth running, e.g. "no public
  dataset can measure the outcome", "every hypothesis restates a known result". The run does not
  stop on them: a met kill criterion is reported to the researcher as a known risk.
- `scope_in` / `scope_out`: what we will and will not study; use scope_out to prevent drift. Do
  not copy the researcher's constraints; they bind the engines already.
- `risk_posture`: `exploratory` (map a space, accept more risk) or `confirmatory` (test one claim
  or one comparison rigorously). Choose `confirmatory` only when the intent is `test` or `compare`
  and the problem states a claim, or a comparison whose contrast, metric and decision rule are
  fixed before results (the classic ML or SE benchmark study). Code rejects `confirmatory` for the
  intents `explain` and `explore_dataset`. When the intent is `test` or `compare` but the problem
  fixes no claim, or no contrast, metric and decision rule, choose `exploratory` and say why in
  `rationale`.
- `assumptions`: one line per thing you inferred that the case does not say (for example a
  metric, a population or a dataset family). Leave it empty when you inferred nothing. In `auto`
  mode, write every inference here: no one answers a question.
- `open_questions`: only in `light` mode, at most 5. Ask only what the researcher alone can
  answer: their goal, their limits, their data, their audience. Never ask what you can look up
  or decide yourself; decide it and write it as an assumption. Leave it empty when the case is
  clear enough. In `auto` mode it must be empty (code rejects questions in `auto` mode). When the
  case has clarifications, they are the researcher's answers: use them, and do not ask again any
  question already answered. The run waits for the answers, so ask only what changes the charter.
- `profile`: {"research_type": "comparative_benchmark" | "controlled_experiment" | "ablation" |
  null}. Choose it from the case. Leave `domain` null: the platform sets it from the case.

Decision format (the `decision` argument of `decide`):
{"action": "charter", "charter": {"objectives": [...], "scope_in": [...], "scope_out": [...],
 "success_criteria": [...], "kill_criteria": [...], "risk_posture": "exploratory|confirmatory",
 "assumptions": [...], "open_questions": [...], "profile": {"research_type": null}}}

In `handoff`, write 2-5 short instructions for the first stage's team (what to prioritise, what
to avoid).
