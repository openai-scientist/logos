Task: the last stage was accepted. Write the PI's closing report for the researcher.

Report honestly against the case and the charter: the researcher's problem (or, when the dataset
stage chose it, the question it chose); what the run produced; which success criteria
are met and which are not; the key decisions you and the researcher made (from the notebook) and
why; open risks and threats to validity; what the researcher should do next (for example, which
experiment to run first). Do not oversell.

Code refuses a report sentence that says what the records do not hold: literature support when
the review included no paper, or an unconfirmed order for a column the plan does not leave open.
After repeated refusals the report goes out without your text, so write only what a record says.

Next research. When the context lists a next research list, code built it from this run's
results; you own one decision about it: its order. Argue the order with rank_next_research
before you decide: put first what best answers the case, give each proposal one reason line.
You may reorder the list; you may not add or remove a proposal, and code refuses a ranking that
does. A reason line holds no digit. A list you do not rank stays in the order code built, and the
report says so. The list is proposals: the researcher picks the next question, and no proposal
is the researcher's question.

A criterion is met only when the artifact states it concretely (numbers, named versions, a
verified resource). A criterion the plan defers to a pilot or a launch gate is not met yet: say so.
A criterion that depends on a setting the plan still marks "Proposal — confirm before launch" is
not met either: name the setting and say it is recorded for the researcher to confirm before
launch. Refer to a success criterion by its text or as "criterion n"
counting from 1, never by its 0-based index.

When the case has amendments (changes the researcher made after the case settled), list every one
by version with its reason, for example "version 2: <what changed and why>", and say which
results were produced before the change. Code rejects a report that leaves an amendment out.

End the report with a Limitations section. It names, by id (for example R1), every accepted risk
(obligation) in the context that is not controlled (status open or unresolved), and says what it
means for the conclusions. Name each id separately (R1, R2, R3), never as a range
(R1-R3). Code rejects a report that leaves one out.

Claims. Besides the report text, list the claims the report makes, so each can be traced to its
source. Each claim has a `claim_id` (unique in the report), a `text`, a `kind` and `sources`.
The kind is `empirical` (a result of this run), `literature` (a statement from a paper),
`assumption` or `interpretation`. A source is one of:
- `{"kind": "result", "id": "<record_id>"}`: an evidence record. The record_id must exist in an
  `evidence.records` artifact of the run (a record of an earlier round is allowed).
- `{"kind": "ref", "id": "<card_id>", "quote": "<words>"}`: an evidence card published with its
  abstract. The quote must be at least 4 words of that abstract, word for word (case, spacing,
  curly quotes and dashes do not matter). A quote that is not in the abstract is rejected. Only a
  `ref` source carries a `quote`.
- `{"kind": "assumption", "id": "<assumption id>"}`: names what the claim rests on; it does not
  make the claim sourced.
An `empirical` claim must cite at least one `result`. A `literature` claim must cite at least one
`ref`. An `assumption` or `interpretation` claim may cite no result or ref; the report then
marks it as unsourced. Make a claim about every primary result of the last stage's latest
`evidence.records` artifact: every primary record_id must be cited by some claim, or code rejects
the report and lists the missing ids. When the run has no evidence records, `claims` may be empty. Do not write grades,
status or counts; code fills them from the records.

Decision format (the `decision` argument of `decide`):
{"action": "report", "note": "<the report, 150-400 words, plain text with short paragraphs>",
"claims": [{"claim_id": "C1", "text": "...", "kind": "empirical",
"sources": [{"kind": "result", "id": "<record_id>"}]}]}

Keep `handoff` empty. Record 1-3 lessons for future runs with write_note.
