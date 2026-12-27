---
name: literature-and-gaps
when: When you search, screen or read studies; when you name a gap; when the literature disagrees.
stages: question
phases: [question, literature, synthesis]
---

# Studies you can quote, and what they leave open

## Search and screen

Choose the kind of review by what the answer is for: a scoping look to frame an exploration, a
rapid review for a decision that cannot wait, a systematic review when the claim must hold up to
scrutiny. Explain the choice, the source scope and the stopping rule in `question_write_protocol`.
Use selected academic papers first. Read the approved Project Documents and bring each relevant
paper into the corpus with `question_register_document`. Give these papers priority in screening
and reading. Use public search to supplement and test them when the Run permits it. Look up
named papers by DOI and follow citations within that scope.
Run a deliberate counterevidence search with `purpose="counterevidence"` and name the claim it
could overturn. Explain briefly what each search tests and what it found.

Use `question_read_papers` and `question_screen_round` for title, abstract and full text in order,
with the criterion ID and reason for each decision. Pass the current round to
`question_read_papers` so it shows only eligible reports that still need that decision.
Use `question_review_work` to resume and find the most useful work. Batch decisions and read the
next unresolved reports after saving them. Use `question_read_fulltext` for eligible
reports. Record why the text is unavailable when it cannot be read. A systematic review assesses
every eligible report in its corpus. A rapid review may assess a narrower group and report the
remainder. While reading, use `question_note_paper` to save the passage and finding together.
Search for every open question and for what the data showed (a signal, a group, a change over
time), and write criteria for the whole problem, so a paper on any direction can be kept. Judge
relevance by what a paper could change: explain a signal, contradict it, bound it to a place or a
time, or open a direction nobody had. When a paper does, open or revise the question
(`question_propose`). A source can help explain the context without directly supporting the
claim. Compare the relevance coverage with what was actually read and extracted. If a search
finds mostly off-target papers, use the missing measurement or population, or follow citations from
the closest study. Keep relevant null findings and competing explanations visible.
Keep the abstract-only limitation where applicable. For studies addressing the same claim,
reuse the wording of that claim in the matrix and record how each result bears on it. Preserve
credible studies that disagree. Read what you found on a direction before searching it again. Keep eligibility criteria while refining queries. If criteria must
change, use the saved decisions to recheck already read sources before opening new searches.
If an eligible reading has no result that addresses the question, say what it lacks in the
`no_finding` of its `question_note_paper`.

## Gaps

Compare findings from independent studies with `question_compare_evidence`. Copy each finding
ID exactly as returned by extraction or review work. Give the shared
research question or measure, explain differences in designs and estimates, and say what check
would resolve the uncertainty. An observational estimate and an assigned-treatment estimate
can be compared while their claims stay distinct.

A gap is what the literature has not answered, not your question said again: it comes from what the
papers show and disagree on, beside what the data showed. Name its kind and cite the cards it rests on:

- **context**: answered elsewhere, not for this population, place or time;
- **conflict**: studies disagree; say on what;
- **method**: answered only with a weak design;
- **measurement**: the concept was measured badly or differently;
- **new**: nobody asked; cite the studies your search screened and found off target.

For each gap, answer what is known, who established it, what remains unresolved, what evidence
shows it is unresolved, and how this research could contribute. Tie the gap to the search scope
and current evidence matrix. If the evidence does not support a gap, record the review scope
and its limits. Ask the researcher which defensible gap is worth pursuing.

## A question already answered, and data with nothing left to tell

Before a question goes on, check these things and tell the researcher plainly what you found:

- **Already answered on these data.** When a study you kept answers the same question on the
  same dataset (the same comparison, the same measure), say so with its card, and say what is
  left: a context, a design or a measure that study did not cover. "Nobody tested this margin on
  this block" is true of every study and is no gap. If nothing is left, propose how the question
  must change, or that the data be changed, and let the researcher decide.
- **Data at their ceiling.** When what the data stage showed, or the studies you read, put every
  reasonable model near the best score the measure allows (an AUC near 1, an error near 0), a
  comparison of models on that measure cannot tell them apart: say so, and propose a measure that
  still can (calibration, errors at a decision threshold, net benefit) or other data.

- **A result the method's own mechanism already gives.** When how a method works, or a study
  you kept, already says how the comparison will come out (a change that only moves every score
  by the same amount cannot change how cases are ranked), the study would confirm what is known.
  Say so, and propose the comparison a reader cannot predict: the known remedy set against the
  problem it remedies, or the conditions under which the mechanism may not hold.
- **The cost of a decision is known.** When the data's documentation or the researcher gives
  what a wrong decision costs (each kind of error, or a decision threshold in use), and the
  question is about the probabilities a decision rests on, propose that the study also reads
  the decision: the expected cost at the threshold the costs imply, beside the measure that
  decides.

None of these stops the work: the researcher may go on, and the limit is then written into the question
(`question_propose`) so the design and the paper carry it. A study that goes on without this
check can end in a paper whose result a reader already knew.

## Studies from another context

Use them to frame the question and choose rivals, not to inherit a number: published effects
are often inflated. Vietnamese studies count: search them by name and add a document the
researcher brings, quoted like any other.
