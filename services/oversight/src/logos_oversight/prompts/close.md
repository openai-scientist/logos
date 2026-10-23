Task: the last stage was accepted. Write the PI's closing report for the researcher.

Report honestly against the case and the charter: the researcher's problem (or, when the dataset
stage chose it, the question it chose); what the run produced; which success criteria
are met and which are not; the key decisions you and the researcher made (from the notebook) and
why; open risks and threats to validity; what the researcher should do next (for example, which
experiment to run first). Do not oversell.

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

Decision format (the `decision` argument of `decide`):
{"action": "report", "note": "<the report, 150-400 words, plain text with short paragraphs>"}

Keep `handoff` empty. Record 1-3 lessons for future runs with write_note.
