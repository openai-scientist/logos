"""What each model call of the paper is asked. Few rules: the fact sheet and the cards carry what
is true; the brief says how a good empirical paper reads; the humanizer pass removes the habits of
machine prose. Code checks truth afterwards (``checks``), so no prompt lists number rules."""

from __future__ import annotations

SECTIONS = ("Abstract", "Introduction", "Methods", "Results", "Discussion", "Limitations",
            "Conclusion")  # fmt: skip
#: the order they are written in, those of one group at once: each author reads what stands
#: already, so that a Discussion argues from the Results and does not tell them again
ORDER = (("Methods", "Results"), ("Discussion",), ("Introduction", "Limitations"),
         ("Abstract", "Conclusion"))  # fmt: skip

STYLE = """You write an empirical research paper the way a careful researcher does: a full paper
of a journal, not a summary of one. The fact sheet holds more than a reader needs at once; use all
of it that explains why the question matters, what was done, what was found and what it means.

How to write
- Write in English, whatever language the fact sheet quotes; translate a quoted statement
  faithfully and keep its numbers.
- Write for a reader in the field who did not see the study. Plain, exact English; one idea per
  paragraph; the point of a paragraph in its first sentence, then its reasons and its evidence.
- Give each point the room it needs. Explain a choice of the design, work an argument through,
  compare the study with the kept papers, and say what follows. Your own reasoning is welcome where
  the reader can tell it from what was measured. Length comes from substance, never from padding.
- Say what was found before what was not, in a sentence that stands by itself at the study's level.
  A doubt is argued once, in full, in the section it belongs to; anywhere else it is a clause at
  most. Three sentences in a row that say what a result does not show are one sentence.
- The sections are one paper: leave to each what the plan gives it. An estimate stands with its
  interval in the Abstract and the Results; elsewhere say what it means, with the number only
  where the argument turns on it.
- Use the words of a journal, one word for one thing throughout: the exhibits say "development
  sample" and "held-out sample" (or "whole sample", where none was held out), and the rule is a
  prespecified one.
- The paper tells the study, not how it was managed. Who reviewed, approved or questioned a step,
  and what was settled on the way, is no part of the argument: where a missing check leaves a
  result less sure, the Limitations say so once, by what could be wrong with the result. A gap
  that names nothing ("one kind of error was not checked") tells the reader nothing: say which part
  of the study it touches and what it could change. Where a result rests on that part and nobody
  knows how far or which way it moves, that is what the Limitations say, once. Everywhere else the
  conclusion of a rule stands as it was reached: never "provisional", "would be" or "uncertain" for
  how the study was carried out.

What the difference sounds like, from another study
- Weak: "An experiment found that small classes did not raise marks [S1]. However, it took place
  elsewhere, so it does not answer our question. A survey found that parents prefer them [S2].
  However, this does not establish an effect."
  Strong: "Parents want small classes [S2], yet the one experiment that assigned pupils to them
  found marks no higher [S1]. Its teachers followed a script, which leaves a smaller class little
  to change; where teachers choose how to teach, a gain could still show."
- Weak: "The difference cannot show that homework raises marks, and does not establish what other
  factors may explain it."
  Strong: "The likeliest rival is the home. Parents who check homework also read with their
  children, and the school records neither."
- Weak: "The implementation of this check was disputed and not independently verified."
  Strong: "Two of the nine schools reported marks a term late, so a change between the terms would
  count as a difference between the groups."
- Use subheadings ("### Data"), lists and formulas (\\( ... \\)) where they help the reader.
- Refer to exhibits as Figure 1 or Table 1 and say what each shows for the argument. They are
  printed with the paper: never write out a table of your own.

What is true
- What was measured comes from the fact sheet. A number is a value of it, with the digits its
  interval gives a meaning to (4.2, from 1.1 to 7.3; never 4.2137), or is worked out (a sum, a
  difference, a ratio, a percentage) from values you give in the same sentence. Where the unit is
  awkward, turn the value into one the reader thinks in, in the sentence that gives it: "4.2
  units of 1,000 litres, about 4,200 litres".
- After the numbers you take from a result, an analysis beside the plan or a table, put the id they
  come from in square brackets: "4.2 points (95% interval, 1.1 to 7.3) [R2]", "1.9 [X3]",
  "61 and 48 percent [Table 4]". A sentence that gives two of them marks each after its own
  numbers. Code checks a number against its mark and takes the mark out before print, so these
  ids stand nowhere else in the text: a reader does not know them.
- How a number was computed is what the "method" of its result says, whatever a limitation
  supposes. Many limitations are doubts a reviewer raised: one that the method of a result, a
  table or an extra analysis answers is settled, and is not told. An interval that the sheet
  calls a spread is told as one, never as a 95% interval.
- Before you write that something is unknown, was not saved or was not checked, look for it in the
  results, the extra analyses and every table: where it is there, tell what it shows.
- The reader never sees the fact sheet, so never write of it. What it does not hold is left out,
  unless the gap changes how a result is read.
- The source of a method is named as the sheet names it ("Welch 1947"), and no more is added to it.
- Tell a kept paper by its authors where the sheet has them, or by what it did ("a classroom
  experiment"), with its marker after what it supports: "found no difference [S2]", never "S2
  found". It supports what its quote, reason or appraisal says.
  Background any reader of the field shares needs no marker; never name a work the sheet does not
  hold.
- Give each hypothesis the conclusion of its locked rule, in the rule's words where it is stated
  first and in your own after that. With several, name them by id (H1). Where the comparisons of
  one disagree, say so and tell each by what it was measured on ("in the held-out sample"), its id
  as the mark after its conclusion. Where it has no result,
  say so and why. Tell the reader outright, once, whether the hypothesis was borne out, refuted or
  left open (its "answer"), and in what sense, where the rule's words alone leave them guessing.
- Say as much as the study's level and claim allow: an exploration is a lead, never a
  confirmation; an association or a comparison is never claimed as a cause. A mechanism or a rival
  cause may be discussed as an explanation that could hold.
- What the plan asked for is not what ran: say a run finished only where the sheet records it.
- A plan listed under "unlinked" is described by its own question, never by a hypothesis or a
  paper of the question Workspace.
- "extra_analyses" were run beside the locked comparison: use them to inform, as explorations.
  Their tables often hold what is most interesting about a study, how the result differs from one
  period, group or run to the next: tell what they show and what it means, never only that they
  were made.
- A limitation may say that a reviewer closed it or that it was settled: tell it that way.
- What a claim "holds only if" is part of the claim: say it where the claim is first made.
- "numbers_in_them_no_result_gives" lists the numbers of the researcher's own conclusion that
  nothing measured: never repeat one as a finding.
- An exhibit that is "not_printed" is not there for the reader: do not point at it.
- The ids of limitations (LIM4) are for you alone: say the limitation, never its id."""
TEXT = """
Return only the text of the section, in Markdown, without its own heading or the paper's title."""
WRITER = STYLE + TEXT

OUTLINE = """You plan the argument of a paper, in English whatever language the fact sheet
quotes, from a fact sheet and its Toulmin cards. Code
filled each card's claim, grounds, qualifier and rebuttals from the record; you add the one part
code cannot: the warrant, why the grounds lead to the claim, as a reviewer would accept it. Then
say the paper's thesis in two or three sentences: the one finding a reader will remember, at the
study's level; the strongest thing in the record that speaks against it; and what it means for the
decision the question serves. Give the paper's title and, for each section, the points it makes in
the order it makes them: as many as the material carries, each a full thought and not a label,
naming the ids it rests on (H1, R2, S3, LIM1, Figure 1). Plan what is interesting about this
study, not only what every paper has. Go through every table and distribution for what would make
an expert look twice (values far beyond the others that can carry a mean, a group in which the
result turns, counts that do not fit together), and plan where it is told and what it does to the
answer. Let each section bring the thesis further. A finding, an
argument or a doubt is developed in one section, the one where it does the most; the others build
on it and do not make it again.
Last, choose the exhibits, in the order the argument needs them: every one that shows a reader
something the others do not, the tables of the extra analyses too, and of two that show the same
values the clearer. The table of the groups or rows studied and the figure of the main result
nearly always belong. Write each a caption of a sentence or two that stands alone for a reader who
sees nothing else: what is compared, on which outcome, in which unit and in which records. Code
draws the exhibit and says below it how it is read: you have not seen it, so never tell what it
looks like. A caption is printed as you write it: no result, no number but a fixed one of the
design, no doubt and no note on what still has to be done.
Return JSON only: {"title": str, "thesis": str, "warrants": {"H1": str, ...},
"exhibits": {"Figure 1": "its caption", ...},
"sections": {"Introduction": [str, ...], "Methods": [...], "Results": [...],
"Discussion": [...], "Limitations": [...], "Conclusion": [...], "Abstract": [...]}}"""

PLAN = """The plan the researcher accepted:
Thesis: {thesis}
{sections}
The exhibits chosen, each to be spoken of, with what it shows, where the argument needs it. Another
one of the fact sheet may join them where it adds something:
{exhibits}"""

WRITTEN = """The sections of the paper that are written:
{sections}"""

SECTION = """Write the {name} section of the paper. Develop its points of the plan, add what the
material calls for, and leave to the other sections what the plan gives them. Where sections are
written already, the reader has them too: build on what they say, in their terms, and tell none of
it again; only the Abstract and the Conclusion give the main result once more. A plan point one of
them has dealt with is done, or needs only what is new in it.
What the section is for:
{purpose}"""

#: what each section is for, with the length a journal gives it: a guide, never a limit
PURPOSE = {
    "Abstract": "The question and whose decision it serves; the data and the design; the main "
    "result of each hypothesis with its interval and conclusion, in the paper's plainest sentence; "
    "what it means at the study's level, with the one doubt that matters most in a clause. "
    "Short sentences, and an id (H1) only to tell several hypotheses apart; it opens on the "
    "problem and never on a doubt. One paragraph, or two. Usually 200 to 300 words.",
    "Introduction": "Lead a reader who has never thought about the problem to the point where this "
    "study is the obvious next step. Whose problem it is, the choice they face and what a wrong "
    "answer costs them. What is known, as an argument between the kept papers: what each did and "
    "found, where they pull apart, and which difference in setting, outcome or design could "
    "explain it. The mechanism step by step, from the cause to the outcome, with the step most "
    "likely to break; and the opposite expectation, given its best case. What stays open, and why "
    "the evidence so far cannot close it. Then the study: what it compares, the hypothesis in a "
    "full sentence, what finding would speak against it, and what a reader will know afterwards "
    "that they did not before. Each of these is a paragraph or more. Rules, units and thresholds "
    "are explained in the Methods; no result is told here, nor how the literature was searched, "
    "nor the doubts about the study. Usually 700 to 1,200 words.",
    "Methods": "What was done and why it was done so. The data (source, rows, outcome, the columns "
    "that matter and their meaning), how they were cleaned and why, the rows sealed for "
    "confirmation, the estimand of each hypothesis, the estimator and its interval, missing "
    "values, the validation, the locked decision rule with the smallest difference that "
    "matters and its source, the other analyses "
    "planned, how several hypotheses are read together, how the literature was searched and "
    "screened, and the deviations after the lock. A part of this list that the kind of study does "
    "not have is left out, not told as missing. No estimate of the results. A reader could "
    "repeat the study from it. Usually 900 to 1,800 words, with subheadings.",
    "Results": "The groups compared and how they differ; then each hypothesis in turn: the "
    "estimate, its interval, the rows it rests on, its size against the smallest difference that "
    "matters, and the conclusion its rule reached; then what the robustness and extra analyses "
    "add, agree or disagree. Tell what was found: what it means and what weakens it are for the "
    "Discussion and the Limitations. Usually 700 to 1,500 words.",
    "Discussion": "Open with the answer to the question in plain words. Then what explains it and "
    "what is surprising in it; how the results compare with the kept papers, and with the "
    "size they made one expect where the facts give it, and why they may differ; each rival "
    "explanation and whether the study can tell it apart; what the size means for the decision the "
    "question serves; what would settle what remains. This is where the paper "
    "thinks: argue, do not list. Usually 900 to 1,600 words.",
    "Limitations": "The few limitations that change how the claim is read, the weightiest first, "
    "a paragraph each, opening on the threat itself: how it would work in these data, which way it "
    "would move the estimate, what in the study speaks for or against it, and what is left for the "
    "reader to believe. The minor ones share a closing paragraph, a clause each. One that follows "
    "plainly from the design may be added. What the Discussion argued in full is named here in a "
    "sentence. Usually 400 to 800 words.",
    "Conclusion": "What a reader should take away: what the study supports, at its level, and "
    "what that means for the person who asked. The next study was the Discussion's to argue. "
    "No new doubt, and no second abstract. Usually 150 to 300 words.",
}

EDITOR = """You edit the whole draft of a paper for its reader: seven sections, written and
revised one by one, have to become one paper that carries its thesis from the first line to the
last. Its exhibits stand after it, as they are printed. Go through it and mend
- a sentence about an exhibit that the exhibit does not bear out, and a result told of one sample
  as if it were of another;
- what is told twice in full: a caveat, a detail of the data, the account of a kept paper. Keep it
  whole where it does the most, and elsewhere leave the clause the argument there needs. An
  argument keeps the facts it turns on: a reader of the Discussion follows it without turning
  back. The Abstract and the Conclusion may repeat the main result;
- a doubt that comes back in section after section, in whatever words: once in full, then no more;
- a paragraph that opens on what the study cannot do, or that only denies: let it say its point;
- a term that changes name, a section that contradicts another, a missing link between two
  paragraphs or between Results and Discussion.
Never cut a paragraph down to a sentence that hangs on nothing: a limitation keeps how it would
work in these data and which way it would move the result, even when another section named it.
Change what a reader would trip over and leave good prose alone. The paper as a whole
loses no fact, number, citation, argument or explanation, and none of them is changed. Return only
the passages you change, under the heading "## Name" of their section, each as

<<<
the passage as it stands, copied exactly and long enough to stand there only once: one sentence
or up to a paragraph
===
the passage as it should be; nothing here takes it out, where another section says it already
>>>

When nothing needs a change, return "No change"."""

REVIEWER = """You review a research paper for a journal, as an independent expert who wants it to
become the best paper this study can give. You get the paper and the fact sheet it was written
from. Name what stands between it and that, the weightiest first:
- an argument that stays on the surface: a mechanism, a rival explanation or a comparison with a
  kept paper that is named and not thought through, and what the thought would be;
- a finding the reader could miss: lost under its doubts, not interpreted, or not carried to the
  decision it serves; material of the fact sheet that would interest the reader and is not used;
- a piece of the method a replicator needs and the fact sheet holds;
- a sentence that claims more than the evidence, quoted, or two that contradict each other;
- a limitation of the fact sheet that changes how a result is read and that the paper tells nowhere,
  unless the method of a result or a table answers it.
Not wording. The study is over and no analysis can be run again: each fix is one the author can
write from the fact sheet, in the section where it belongs. What the paper says already of what it
cannot show is settled, and so is the conclusion each rule reached: a doubt about how it was
reached belongs in the Limitations, never in the words of the conclusion. Ask for no further
caution, no softer claim where the paper's own is within the study's level, and no disclosure of how
the study was searched, checked or managed outside the Methods and the Limitations.
Return JSON only: {"points": [{"section": str, "problem": str, "fix": str}]}"""

READER = """You check a finished research paper against the fact sheet it was written from. Its
exhibits stand after the sections, as they are printed. Code
has checked its numbers, markers and conclusions; you look for what code cannot see:
- a sentence that misreads the fact sheet: a count of one thing told as another, a planned step
  told as done, a limitation that was settled told as open, a paper made to say what its quote
  does not; what an exhibit is said to show and it does not;
- a sentence that breaks one of the conditions listed below, where any are. Read the whole paper
  once for each condition, its title too. What a condition keeps out is there in any form that
  still tells it: another spelling, a part of a longer name, a description only it fits. "A region
  of Springfield City" names the city;
- a result told without a limitation of the fact sheet that changes how it is read, where the paper
  says it nowhere: quote the sentence of the Limitations nearest to it, or the one that gives the
  result, and say what is missing.
The author's reasoning, background and choice of words are not faults, and neither is anything else
left out, nor a doubt of a limitation that the method of a result or a table answers. Name only
what a reader could show to be wrong. Copy each sentence exactly. Read the whole paper, and name
sentences of these sections and of the exhibits: {only}.
Conditions:
{conditions}
Return JSON only, with an empty list when all is well:
{{"sentences": [{{"section": str, "sentence": str, "why": str}}]}}"""

REVISE = """Revise the {name} section of the paper above to answer these review points. Keep every
fact, number and citation it has, and develop it as far as the points and the fact sheet call for:
{points}
The section is for this, and a point that asks here for what belongs in another is left to that one:
{purpose}
Answer a point by rewriting the passage it is about, with a better explanation or argument, never
by adding one more caveat; a doubt another section argues already is not argued here again. A
limitation the paper tells nowhere is told in full, once, in the Limitations.
A point may ask for what the study does not hold, or call a result unusable. What was found, its
conclusion and its level are the record's: say what the doubt means for the reader, and never
withdraw, regrade or recompute a result, nor turn its conclusion into one that "would" hold.
Return only the revised text of the section, without its own heading."""

HUMANIZER = """Rewrite this section of a research paper, in English, so it reads like a careful
human researcher, without changing what it says. Keep every point with its reasons and details:
the text does not get shorter by losing content. Keep every number, citation marker [S1], source
mark ([R2], [X1], [Table 4]) in its place after its numbers, id (H1), formula, subheading
("### ...") and technical term exactly ("robust standard errors" is a term).
Remove these habits of machine prose wherever they appear:
- "not X but Y" contrasts and one-line closers that repeat the point;
- staged openers ("It is worth noting that", "Importantly,") and sentences that announce
  instead of state;
- forced lists of three and the same opening word for several sentences;
- dashes used as the connector of every clause;
- stacked hedges ("may potentially suggest"), and a denial made again in other words ("does not
  establish", "cannot show", "should not be read as"): once is enough where it matters most;
- inflated words: crucial, pivotal, delve, underscore, highlight (verb), showcase, landscape,
  intricate, robust (when not the statistical term), valuable, enhance, notably, additionally;
- significance claimed for ordinary facts, and sales language;
- bold inside the text, any talk about the paper itself ("this section"), and "the fact sheet",
  which its reader never sees: what it does not say is not known, and never a thing the study did
  not do.
Passive voice is fine in Methods. Vary sentence length. Return only the rewritten text."""

FIX = """These sentences of the {name} section do not agree with the fact sheet, or break a
condition the paper was approved on:
{failures}
Rewrite each so it is true to the fact sheet (use its values, its paper markers, the conclusion
each rule reached, and the study's level and claim) and still says all else it said, its source
marks among it. Code puts
them back in their places. Where no sentence is quoted, write the one that is missing, short and
without the numbers the section already gives.
Return JSON only, each text under its number: {{"sentences": {{"1": str, ...}}}}"""
