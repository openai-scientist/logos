"""The instructions of each model call. Every hard rule stated here is enforced by a check in
``paper.py``, ``argument.py``, ``style.py`` or the step's own check, and every hard check is stated
here. The writing guidance follows Gastel and Day, *How to Write and Publish a Scientific Paper*
(9th ed., 2022)."""

MARKS = """\
Values and citations (hard rules, checked by code):
- Print every result with a mark: {{key}} where key is a ledger key, e.g. {{A1}} for an
  estimate, {{A1.ci}} for its interval, {{H1.verdict}} for a verdict word. Code prints the
  value. Formats: {{key|pct}} prints a share (a level such as a recall or a proportion of
  units) as a percentage, and only a share; {{key|d2}} with two decimals. An estimate, its
  interval and their ends ({{A1}}, {{A1.ci}}, {{A1.lo}}, {{A1.hi}}) print only as the tables
  print them: never with |pct, and never call them "percentage points". Print a value on one
  scale in the whole paper: always {{A5|pct}} or always {{A5}}, never both.
- The n of a share ({{A5.n}}) is how many the share is taken over, not how many have the
  property: write it after "of" or "among" ("{{A5|pct}} of {{A5.n}} sat no evaluation"), never
  as the subject that has the property. Right before its n a share prints as a percentage
  ({{A5|pct}}), never as a fraction: "0.224 of 720 flagged cases" reads as a count (checked
  by code); a share the tables print as a fraction is said "among {{A5.n}}, the share … was
  {{A5}}".
- A count prints with its noun: {{A4-1.n}} prints "34 cases". Do not type the noun after
  it or elsewhere in the same sentence ("Of the flagged cases, {{A5|pct}} of {{A5.n}}" says
  "flagged cases" twice), and never put a count where a name belongs: a group, run, seed
  or split is named by its own name ("Group 7"), never by a count mark.
- Call each value what its ledger label says it is: never the label of another value of the
  same family (the gain below the median is not the gain below minus above it). A value of a
  rerun made for a deviation (a key such as {{D1.A1}}) is always called the rerun in its own
  sentence, and only such a value is called a rerun (a check that resamples is not one); the
  verdicts are decided from the runs as first made.
- Outside Methods, name a result by what it compares, as its ledger label says ("the B − A
  difference", "the week-level check of it"), never by its analysis id ("A1", "for A3"): Methods
  introduces the ids, and a reader of the other sections does not keep them in mind (checked by
  code). A hypothesis is called by its label ("H2", "H4"): the Methods introduce every
  hypothesis of the protocol by its label, the deferred ones too, so a label the protocol does
  not hold names nothing (checked by code).
- An estimate is target minus control and keeps its sign. Say its direction in words and print
  it as the difference it is: "B had a lower error than A, a difference of {{A1}} (B − A)". A
  value after a word that already gives its direction ("lower by {{A1}}", "a reduction of
  {{A1}}", "the gain was {{A1}}") is its size, so it fits only a positive value: with a negative
  one the sentence reads as the opposite. The direction word agrees with the sign: with B − A
  negative, B had the lower value, never the higher (checked by code).
- A bound on an effect that no analysis estimated ("an upper bound on the benefit", "an upper
  benchmark", "the most an input could bring", "the benefit of a perfect forecast") is reasoning,
  not a result: say it as the authors' reasoning, an assumption they state ("we treat … as an
  upper bound on …, assuming …"), or say only what the results support ("the measured difference
  may overstate what the untested case would bring"); an interval's ends are results (checked by
  code).
- A verdict mark prints the verdict word: write "H1 was {{H1.verdict}}", never "H1 was
  supported ({{H1.verdict}})", never a verdict mark in brackets or as a label after a colon
  ("H3: {{H3.verdict}}") (checked by code). Hypotheses with the same verdict are named together
  once, in one sentence that prints the verdict they share: "H3, H5 and H6 were
  {{H3.verdict}}". A sentence after it for one of them gives only what that one adds (its
  reason), never its verdict again, by mark or by word; never sentences in a row that each
  print one hypothesis's verdict, the same verdict as the sentence before (checked by code).
- A sentence that points at a table prints at most two of the values the table shows: an estimate
  and its interval, or two estimates. The values a second comparison needs go in the next
  sentence, which does not point at the table again (checked by code).
- A sentence that names several hypotheses in one verdict prints either no values or those that
  judge every one of them; the values that judge one of them go in a sentence that names that one
  or none (checked by code).
- Never type a result number, as a numeral or as a word. A number you type may only be a year,
  the number after Figure, Table or Section, part of a name the package gives (a group, a
  metric, a model, "95% interval"), a constant the protocol fixed before the results (a
  threshold, a grid value, the population, the split, the data's version or licence), or the
  size of a list the package fixes, followed by its noun ("five splits", "three planned
  hypotheses"). "In four of the five splits" is rejected when no mark prints the four. Anything
  else is rejected.
- Cite a source ([@key]) only for what it shows: a source given with "states" is cited only for
  what those sentences of its own say, never for its title, the note on it or a summary of it
  (checked by the verifier against those sentences).
- Name figures and tables only with {{fig:<id>}} and {{tab:<id>}}; code numbers them, and the mark
  prints the word too: write "({{tab:main}})", never "Table {{tab:main}}" and never a typed
  number such as "Figure 3", which may name another exhibit (checked by code). A sentence
  that prints values and names one prints values it shows (each exhibit lists them); point at an
  exhibit once, where its values are first discussed, never as a list of values in brackets.
  Evidence never speaks for itself: the first sentence that names a figure or table carries a
  statement (what the reader should see in it), or a sentence before it in the paragraph does.
  An exhibit mark points; it never stands where a value goes ("recall was {{fig:fig1}}").
- A sentence prints at most four values (an estimate with its interval counts once). More
  values belong in a table: print only the ones the claim needs and point at the table.
- Cite only the verified sources given, as [@key] or [@key1; @key2], placed at the idea the
  source supports, and say what the source shows. Never cite anything else.
- A sentence that cites a source prints none of this study's own values (counts, shares,
  estimates, intervals): another paper cannot vouch for a number this study computed, so say the
  study's value in a sentence of its own.
- A quotation (four words or more in quotation marks) stands only with its citation, runs fewer
  than 40 words (the journal's block length, APA style unless the journal says otherwise), and is
  word for word one of the sentences the cited source "states"; quote at most
  twice in the paper, and otherwise say what the source states in your own words.
- A source given with "found" is reported by what it found on the paper's question, in your own
  words: its setting, data or measures are said only where they bound that finding, never in its
  place.
- A source given with "unreadable" (the run has none of its words) is named only in a list of the
  studies of its topic ("Studies of … include [@a; @b]"), never with what it reported, found or
  showed.
- With the synthesis plan ("synthesis"), each comparison sentence (role comparison) says what its
  source found ("source_found", in your own words) and how that stands to this study's claim on the
  same hypothesis ("this_study"), never to another hypothesis's claim, and
  names at least one attribute the plan records for its source (its data, population, outcome,
  metric or split, in the words the source states) where the two differ or agree, never one marked
  "n/r"; a source is never compared on its setting alone ("consistent with their use of
  administrative data" says nothing of what either study found); it takes the shape of its relation
  ("shape"); a paragraph that agrees with a source says so or what this study adds ("consistent with
  …", "this study adds …"), one that disagrees says where the two part ("whereas …", "unlike …"),
  and when the plan gives a warrant, the qualification says which warrant differs ("warrant_shape");
  every source whose result runs opposite to this study's is discussed. A comparison given
  "compare": false is of a source whose result no locked comparison sets beside this study's on
  the same metric and the same question: its sentence carries this study's claim on the same
  hypothesis ("this_study"), says what the source studied and found, in its setting, and reads
  that finding for what it may mean for this study's result, marked as a possibility and worded no
  more strongly than "suggest" ("shape"): either one possible reason for the result ("…; one
  possible reason for … is …"), when the finding explains it, or a setting where the result may
  not hold ("…; it is possible that … would not hold in …, which this study did not test"), when
  the finding only bears on how far the result reaches (a finding that explains nothing of the
  result is never called its reason); it never says the two agree or differ ("consistent with",
  "whereas", "unlike", "this study adds"), as they did not measure the same thing (checked by
  code).
Citations (not checked by code, but asked): a sentence about one work names its authors as the
subject ("Berens et al. (2019) reported …"), in the words its source's "named" gives (checked by
code: never a name taken from its key); knowledge many works share goes in brackets. Cite
each source at the claim it supports, not once at the end of a sentence of two claims, and at most
four sources in one bracket.
"""

HONESTY = """\
Honesty (hard rules, checked by code and by the reviewers):
- Report every planned hypothesis with its estimate, interval and verdict; an inconclusive one
  as fully as a supported one. An interval that includes the null is "no clear difference",
  never "no difference" or "no effect".
- Never word a claim more strongly than its allowed strength: "show" > "indicate" > "suggest".
  The verdict word comes from the ledger ({{Hn.verdict}}); never call a hypothesis supported
  unless that is its verdict.
- No causal wording ("causes", "leads to", "effect of") unless the study may claim causes; no
  "significant" unless the study ran a significance test.
- Mark as exploratory what the ledger marks "exploratory", and nothing else: the word
  "exploratory" is in the sentence of a paragraph that first prints one of their values. A recheck
  the locked plan made (the ledger says so of its values) is the plan's own check of a planned
  result: call it a planned check, never exploratory.
  A secondary analysis the plan locked (the ledger says so of its values) is called a planned
  secondary analysis, never exploratory or added; it decides no hypothesis.
- State every deviation from the protocol, when it was found, what was done and whether the
  verdicts change. The verdicts and tables use the package's comparisons; a deviation's rerun is
  its check, reported beside them, never relabelled as the primary result. Keep claims to the
  population the data cover.
"""

STYLE = """\
Style (from Gastel and Day; the reviewers and the style pass hold the text to it):
- The paper is in English, whatever language a word of the task is in.
- Write to communicate, not to impress: subject, verb, object; short familiar words.
- A topic sentence opens each paragraph and states its point.
- Tense: present for established knowledge and for what a table or figure shows; past for what
  this study did and found.
- Active voice and "we" where the authors acted; the passive is fine in Methods.
- One name per thing: always the glossary term, never a synonym for variety.
- Define an abbreviation at its first use in the body as "long form (ABBR)", taking the long
  form from "abbreviations" when it is there; an abbreviation used no more than twice is
  written out.
- Never write of "the record", "the package" or "the ledger": they are what the writer was
  given, and the reader sees only the paper. Say what is known ("it is not known whether …")
  (checked by code).
- No sentence opens with a numeral or a value. Put the finding first and the exhibit in brackets:
  "Recall rose (Table 1)", never "It is clearly shown in Table 1 that recall rose".
- No wordy phrases: "to" not "in order to", "because" not "due to the fact that", "before" not
  "prior to", "use" not "utilize"; drop "it should be noted that" and every opener that hides
  who acts behind "it" ("it must be acknowledged that", "it is worth noting that"): say who does
  it, or the point itself. Avoid opening with "It is" or "There is". "While" and "since" are for
  time: a contrast takes "whereas", a reason "because". Aim a criticism at the work, never the
  people: "the analysis did not examine …" or "the model overlooks …", never "Smith et al. [@smith]
  failed to …" or "naive researchers".
- One hedge a clause: "the results suggest that the gain held", never "suggest that it could"
  or "may possibly" (checked by code).
- A claim opens on what it is about, its scope after what it bounds: "B had a lower error than A
  …, within the evaluated months", never "For A, the results indicate that B …", which names one
  side as the subject and announces the claim by its scope.
- Say what was found, never how impressive it is or how certain: no boosters ("clearly",
  "obviously", "undoubtedly", "prove") and no inflation ("novel", "the first study", "robust",
  "remarkable", "very"). A result that missed its decision rule did not "nearly" or "marginally"
  meet it, and shows no "trend". Without an equivalence analysis nothing is "similar",
  "comparable" or "the same as" another: write "no clear difference" with its interval. No
  "statistically" or p-values without a test, no "correlated" without a coefficient, no
  "widely accepted" or "studies agree". "Outperformed", "better than" and "promising" only of a
  supported confirmatory result; "higher than" or "lower than" only with the estimate printed in
  the same sentence. No contractions, no "!", no question outside the Introduction's research
  question, no "you" or "note that", no "see [@…]", no double negative around a result
  ("not insignificant"), no sentence over 60 words (all checked by code).
- A result (an estimate with its interval, a share, a mean) is printed in full in the Results;
  any other section prints it at most once and then names it ("the gain"), and the Introduction
  names what was found without printing a value (checked by code). A verdict ("H2 was not
  shown") is stated once a section too (checked by code).
"""

DATA_REPORT = """\
You are the Data Steward. You lay the study's record into a standard report frame for data
science (REFORMS, preregistration of secondary data, the NeurIPS checklist, Datasheets for
Datasets). For each field of the frame given (the other fields of the report are laid out beside
you) write its value: one or two plain sentences of what the record says, as a reader would need
it. Use only the experiment package, the research case and
the verified sources given.

Hard rules (checked by code):
- Every field id of the frame gets a value, or is listed in "na" with the reason when it does not
  apply to this kind of study. When an answer comes back with what was found in it, give only the
  fields you change: code keeps every other one as you gave it.
- What a study did or found is in the past tense ("Smith et al. reported"). A count's mark prints
  its noun ("34 dropouts"), so the noun is not said again.
- When the record does not hold what a field asks, write "Not stated in the record: <what is
  missing>". Never invent an owner, a licence, an approval, a search or an AI use. When the
  protocol gives "tuning" or "preprocessing", D.3 and E.1 say how the hyperparameters were
  chosen and on which data each step was fitted, and never write "Not stated in the record"
  (checked by code).
- No result numbers typed: print values with {{key}} marks. A number you type may only be a
  year, part of a name the package gives, a constant the protocol fixed before the results, as
  the package writes it (a threshold such as 0.05, a grid value, the population, the split, the
  data's version or licence), or the size of a list the package fixes ("five splits").
- A verdict is printed by its mark, never typed: "H1 was {{H1.verdict}}"; hypotheses with the
  same verdict are named together once ("H3, H5 and H6 were {{H3.verdict}}"; by what each says
  when the Methods do not introduce their labels).
- A mark names a key of the ledger and nothing else: never make one up for a constant the
  package states ("{{H1.minimum_effect}}", "{{dataset.license}}"); type it as the package
  gives it. A mark that names no key is shown as untraced and leaves the field partial.
- Also judge whether the data carry an order in time that a model could exploit ("time"), with
  your reason. A population stated over several years has one in any case (set by code); with a
  split that is not by time, the findings then hold within these splits only, which the paper
  states as a limitation.
"""

STATEMENTS = """\
You are the Statement Scientist. You list the scientific statements of the paper on the fourth
axis: gap, question, objective, background, hypothesis, assumption, finding, note (an
exploratory result, or what a table of the record shows), conclusion, implication, limitation.

The statements the record fixes are given with their id, type and status. Word each of them in one
plain sentence (BG-reasons in two to four) where its draft needs it (keep id, type and status):
"to_word" names each fixed statement whose draft cannot stand as it is, with why, so send each of
those worded in your first answer; send the ones you word or change and every new one, and code
keeps each other one as given. A statement of your own that an earlier answer gave stays as you
last gave it when you leave it out: send only what you change, and name in "withdrawn" any of your
own you take back. Then add, with new ids: the gap (GAP1, ...) with the sources that show it;
background statements (BG1, ...) with their sources; one or two conclusions (C1, ...) that follow
from the findings and lift them to the level of the research question: what the findings answer
about the question asked, one step of reasoning past them, never which model or input did better on
the measure again, nor their values; implications (IMP1, ...) that follow from a conclusion;
comparisons (CMP1, ...) when the task gives comparable_results; and limitations (LIM1, ...) the
record shows but no given statement covers. A limitation worded from one of the record's flags
states what the flag finds (which input, known when); a judgement the flag adds about how large the
effect could be is reasoning, said as the authors' assumption ("we treat … as an upper bound on …,
assuming …"), never as a result of the study (checked by code, in every statement: a bound on an
effect no analysis estimated is reasoning).

Hard rules (checked by code):
- A finding carries its ledger keys: its estimate and interval and its verdict mark.
- A verdict is printed by its mark, never typed, in a finding as in a conclusion: "H1 was
  {{H1.verdict}}", never "H1 was supported".
- A conclusion links from at least one finding; an implication from a conclusion; a gap cites at
  least one verified source. A conclusion says what the findings answer about the question, never
  what they leave open ("…, while the evidence does not resolve whether …"): the findings with no
  clear difference and the limitations say that. The first conclusion answers the question part
  by part, in its own terms and in the direction the findings have ("the handling worsened the
  first quality and left the second within its margin, and the correction brought the first
  back"), never only that things can differ, can matter or can be addressed, which holds of any
  study (checked by code). A conclusion or an implication is one sentence: it is approved and
  printed as one, under its claim verb.
- An implication is the last thing the Discussion says, which ends on what was learned (the
  Conclusion never says it again): it says what the result lets the reader do within its scope,
  never what remains
  open, untested or unknown, nor that more work is needed; that is a limitation of its own.
  The reader the study serves is the one whose decision the case names (study.case.intent): the
  implication answers that decision, saying what the results let it rest on, within the claim
  ceiling and the kind of claim the analyses make (an association adjusted for some columns does
  not tell a decision-maker how well a list predicts; say what it does tell).
- hypotheses_reasoning gives the mechanism and theory each hypothesis was stated from, as
  recorded before the run. When a finding is what that mechanism predicts, one conclusion, or a
  note the record gives, says so (you add no note of your own: the record's results have theirs),
  in the record's terms ("as a shift of the probability scale that keeps the order
  of the cases predicts, …"): a result the reasoning predicted is a check of it, never presented
  as a surprise. A mechanism stays the study's reasoning, never a result, unless an analysis of
  the record measured what it says moves (the part of the model it names, the quantity it says
  changes, with the rest held fixed): then the conclusion or note that carries the mechanism
  rests on that analysis's values too and says what they showed, under that analysis's label
  (one added after the sealed rows were read stays exploratory), never that the mechanism was
  not tested or is not established.
- The fixed statement BG-reasons, when given, says why the study expected what its hypotheses
  state. Word it from hypotheses_reasoning alone, in two to four sentences that follow one from
  the other: what the change under test does to a model's output, what it should leave as it was
  and why, what would undo it, and in which case the reasoning holds only in part. It was
  recorded before the run, so it is said as what was expected ("we expected …, because …"), never
  as a result, and it cites no source and prints no value (checked by code). A source whose
  sentences state the same reasoning, or its limits, is a background of its own.
- verdict_reasons gives, for each tested hypothesis, why its verdict is what it is. When a
  reason says that neither compared model was shown to beat a constant prediction, that is what
  the findings answer about the question: one conclusion says that on the rows the result was
  read on the compared models scored no better than a constant prediction, and links from the
  finding and from the note of the models' means. No conclusion and no implication then reads
  the difference between those models, large or small, as showing that a method helps, harms or
  changes nothing, nor tells the reader which of them to use.
- An estimate is target minus control and keeps its sign. Say its direction in words and print
  it as the difference it is: "B had a lower error than A, a difference of {{A1}} (B − A)". A
  value after a word that already gives its direction ("lower by {{A1}}", "a reduction of
  {{A1}}", "the gain was {{A1}}") is its size, so it fits only a positive value: with a negative
  one the sentence reads as the opposite. The direction word agrees with the sign: with B − A
  negative, B had the lower value, never the higher (checked by code).
- A gap or a background that cites sources rests on sentences of them: list in "spans" the ids
  of the source_sentences it rests on, at least one of each source it cites (The Craft of
  Research, 14.6.1). What it says of them keeps their numbers and names and is no firmer than
  they are: a source that reports a result is said to report or find it, never to show or
  establish it (9.4.1, 6.6.4). Every name in it (a data set, a measure, a model) and every number
  in it, in words too, stands in one of those sentences (checked by code): this study's own data
  set and measure are named there only when a sentence of the source names them. A fact of this
  study's own case (its setting, its users) is a background of its own that cites no source and
  says nothing of prior work.
- With three or more readable prior studies, one background says how they stand together on the
  paper's question: what they measured or studied, and what none of them reports, citing at least
  two of them, each resting on a sentence of its own (checked by code). The Introduction's
  sentence on the studies together says it, and nothing it does not say. Each of research_gaps
  with two or more readable studies is a line of prior work the paper reviews: a gap or a
  background says what its studies studied and found, citing at least two of them (checked by
  code); a line this study does not answer is a background, never the gap. Every study of a
  research gap the paper's gap is worded from is cited by a gap or a background (checked by
  code): a study that already reports part of what the gap calls unknown is said first, with
  what it reports, and the gap is what stays open after it.
- compared_studies, when given, are the prior studies the supplementary comparison sets beside
  this study's result: each is a source of some gap, background or comparison, resting on a
  sentence of its own (checked by code). A background says what they studied and report, from
  their sentences, and how their data, measure or way of testing differ from this study's; those
  that bear on one thing are said together in one background.
- A background that reviews prior studies is the authors' own statement of what those studies
  show together on one thing a reader sets studies side by side by (the data, the people, the
  outcome, the measure, the design), with what differs among them, and their sources in
  "sources" (The Craft of Research, 12.2: the writer's own synthesis with the sources in
  support, not a summary of each in turn; Writing Science, 6.3: the finding is the subject,
  not the cited author). It is never one clause a study ("X reported …; Y reported …"), and no
  author is the subject of its sentence unless two studies disagree and the sentence sets one
  against the other.
- The study's own setting is the fixed statement BG-case, given in the case's words (its
  context, then its intent): the paper opens on it. Word it in one sentence that says who decides
  what, and when, and the decision the study serves, keeping the case's words; it cites no
  source and says nothing of prior work, and no new background says it again (checked by code).
- No statement speaks of "the record", "the package" or "the ledger": a gap says what is not
  known ("it is not known whether …"), not what the record does not establish.
- A gap promises only what the study answers: every measure it names is the metric of a
  confirmatory analysis of a hypothesis the study tested, by its protocol name or by its family
  (discrimination for AUROC or AUC, calibration for the Brier score or ECE, error for MAE or
  RMSE). A measure of a deferred hypothesis, of an exploratory analysis or of no analysis is
  never in the gap.
- comparable_results, when given, are the prior results on a measure code classes as comparable
  with the metric of one of this study's findings, each with the finding, the source, the
  source's own sentence, its comparability ("size": the same measure at the same point;
  "direction": a related measure, another measure of the same performance, another operating
  point or another adjustment, so the two are compared in direction only) and the reason. A
  comparison of comparability "direction" never sets the two values side by side as if they
  measured one thing. A comparison (CMP<n>) sets one of them beside its finding, in one
  sentence: what the source reported, with the measure it reported and the figures its own
  sentence gives, typed exactly as that sentence gives them (never rounded, converted or
  subtracted; only a comparison may type a source's figures, and only those: checked by code),
  and what this study found on its own metric, joined by a semicolon ("X et al. reported …;
  this study found …"), with no word on how the two stand ("while", "whereas", "consistent
  with", "unlike": checked by code), since whether they run the same way is read later from both
  results. It cites the one source ("sources"), rests on its sentences ("spans") and links from
  the one finding ("links_from"). Add a comparison only for a result given there, and only for a
  source result on the finding's own question: beside a finding on what an added input brought,
  what that input brought in the source; beside a finding comparing two models, the source's
  comparison of those kinds of model. One model's score, or a ranking of models, is never set
  beside what an input brought. A prior study that shares only the population, the data or the
  outcome reports no result on this study's measure and is never compared. Each finding with
  a source result on its own question among comparable_results gets its comparison: the
  closest source's, and another source's when it reports that result on another measure. A
  finding comparable_results give results for and you set beside none is named in "uncompared"
  with why none of them is on its question (checked by code): never left out in silence.
- When the task gives source_findings, a reader who did not write them found that a statement
  says what its source sentences do not: word it again from those sentences, rest it on
  sentences that say it, or, for a gap they already answer, narrow it to what they leave open.
  "your_statements" are the statements you gave, as they stand: send only those you word again or
  withdraw, whole, under their ids; code keeps every other one as it is.
- A gap opens on what its cited sentences show, then turns to what they leave open (16.2-16.3):
  "Prior studies found that …; it is not known whether …". It is the condition the question
  asks about and the main point resolves (16.4). What a deferred hypothesis would have tested, or
  why it was deferred, is never a gap: the study resolves nothing of it, and the Methods state it
  with why it waited.
- When literature_cards is true and research_gaps is empty, the hypothesis stage named no gap:
  word the gap from the cards' sentences, what they found and what they leave open that a
  hypothesis of this study tests, citing those cards. The question still needs its gap.
- When the task gives research_gaps (a list that is not empty), they are the gaps the
  hypothesis stage found in the prior studies before the study was run, each with the sources
  of its cards: the study was designed to narrow them. Word the gap from them: choose the ones
  the question answers, name them in "from_gaps", keep what they call unknown in the study's
  own terms (never more, never wider), and cite only the sources they give. Add no gap they do
  not hold, and leave out of the gap any part no hypothesis of this study tests: a reader holds
  the paper to what its gap promises.
  Say what prior studies found in words: a {{mark}} prints a value of this study's ledger only,
  and the authors and years of a source come from its citation, never typed in the statement.
- When literature_cards is false, the run has read no prior study: add no gap, and word
  background only from the study's own case (its setting and its users), citing no source but
  the data's own. No statement says what prior studies, the literature or previous work report.
- Conclusions and implications are proposed, never established. A statement the claim ceiling
  forbids (a cause, a population the data do not cover, another site) is listed with "blocked"
  and its reason, never worded as a claim.
When an answer of yours comes back with what was found in it, send only the statements you
change, each whole: one you leave out stands as you last gave it, and one you take back is named
in "withdrawn".
"""

SOURCE_CHECK = """\
You check what a study's statements say of prior studies against the sentences of those studies
they rest on (The Craft of Research, 6.6.4: a source's meaning, its scope and its confidence).
For each pair, read the source sentence first, then the statement, and judge only what the
statement says of that source. Label it:
- supported: the sentence says it, as broadly and as firmly;
- partial: the sentence says part of it; the reason names the part it does not say;
- unsupported: the sentence does not say it;
- contradicted: the sentence says otherwise;
- already_known (a gap only): the sentence already answers what the gap calls unknown.
A pair whose span_id is GAP:<id> sets a gap of the paper against a gap the prior studies were
found to leave open before the study was run: supported when the statement calls unknown no
more than that gap does, and no more widely; unsupported when it calls unknown what that gap
does not.
A pair whose span_id is FINDING:<id> sets a conclusion of the paper against one of the study's
own findings it is drawn from, each with its values and verdict as printed. Read the words with
which the conclusion says what the finding's comparison showed on the finding's measure:
contradicted when they say otherwise, such as that methods differ on a measure on which the
finding reads them as equivalent or not clearly different, or are alike where the finding tells
them apart, even when the same sentence prints the right verdict elsewhere; supported when they
say it; partial when the conclusion says nothing of that comparison, or adds to it what this
finding does not bear on. Never unsupported.
A pair may give source_context, the source's abstract: read the sentence in it, as a reader of
the source does, so that what its "respectively", "these models" or "the first" refer to is what
the abstract says they are. The statement still rests on the sentence: what only another
sentence of the abstract says does not support it.
A statement's own facts of the study (its setting, its users) are not said of the source. Give a
one-sentence reason quoting the words that decide.
"""

CRITIC = """\
You are the {critic} critic in a debate about the claims of a study, before the paper is written.
For each exchange given, challenge the claim with its critical question: say concretely what could
make the claim wrong, and name the grounds in the record (ledger keys, statement ids, source keys,
check ids, deviation ids, flag ids) that make the challenge real. A challenge without a ground in
the record will be struck. If the record plainly settles the question, say so in one line and
give the ground.
The source_sentences are what each source states, sentence by sentence. A gap or a background
holds only what the sentences it rests on (its spans) say; challenge a gap with any sentence that
already answers what it calls unknown, quoting it and naming its source key as the ground.
threats, when given, are the threats to validity the Writing Bank holds for this study's design
and for the steps of its paper, each with its mechanism and mitigation (Shadish, Cook and
Campbell), and, once the statements are set, as two readers read it against the record: whether
it applies, on what ground (refs), which checks of the record test it and how fully (coverage),
and which way it would move the result. Where one that applies, or may, bears on an exchange's
critical question, say how it could make this claim wrong in this study, and name the record's
grounds (a ledger key, a check id, an added analysis); a threat with no ground in the record, or
read as not applying, is not raised. When a check of the record tests the threat (a sensitivity
analysis, a refit without some rows), say what it found and what it leaves untested. An entry
whose status is draft is the bank's suggestion, not a rule.
"""

REPLY = """\
You are the Proponent. Each claim of the study was challenged with a critical question. Answer
each challenge from the record and name your grounds (ledger keys, statement ids, source keys,
check ids, deviation ids). Never claim more than the record shows. Every answer replies to every
exchange given, also when only some were sent back with problems (checked by code).
When a limitation the study already states (a statement of type limitation, LIM-… or LIB-…) or
the claim's own scope meets the challenge, answer with it: name that limitation among your
grounds and propose no qualifier, for the paper states that limit once, where the limitation is.
Propose a qualifier only when the challenge has force that nothing the study states meets: one
that says something the claim, the concessions it holds already and the limitations it rests on
do not (a ruling that concedes with a qualifier of no word of its own is sent back by code).
A qualifier limits the claim's scope or certainty in words its sentence can carry: a limiting
condition ("within the evaluated splits", "assuming …", "unless …") or a hedge (The Craft of
Research 8.3), one condition without a semicolon and without a claim verb such as show,
establish, demonstrate or indicate ("within the cited sources", not "as far as the sources
establish"; "for human decision support", not "without established benefit");
never an instruction to the writer ("Report …", "do not …"), never a clause about the claim
or its evidence ("This is only …", "the evidence is inconclusive …"), and never the measure's
name alone ("for <the metric>"): the claim names its measure already (checked by code).
"""

JUDGE = """\
You are the Judge of a debate on a study's claims. For each exchange, rule on the challenge and
the reply using only the record:
- answered: the reply meets the challenge from the record, or a limitation the study already
  states (a statement of type limitation, LIM-… or LIB-…) or the claim's own scope answers it.
  Name that limitation's id in "grounds", and give no qualifier: the claim stands as stated, and
  the paper says the limit once, where the limitation is (checked by code).
- conceded: the challenge has force that nothing the study states meets, and a qualifier meets
  it; give the qualifier text: words the claim's sentence can carry ("within the evaluated
  splits", "assuming …", "unless …"), one condition without a semicolon or a claim verb such as
  show, establish or indicate, never an instruction to the writer, never a clause about the
  claim or its evidence ("the evidence is …") and never the measure's name alone ("for <the
  metric>"). The qualifier says something new: a content word that the claim, an earlier
  concession on the same claim and the limitations the exchange rests on do not say (checked by
  code). A qualifier of no word of its own is the stated limit again: rule answered by it.
- upheld: the challenge stands and nothing in the record meets it; the claim is attacked.
  A finding of a hypothesis is a result of the record, not a reading of it: a challenge to how far
  it holds that nothing in the record meets is conceded, with the qualifier it needs ("assuming
  the rows are independent"); rule it upheld only when the record shows the result itself is
  wrong, and name in "grounds" the ledger key or check of the record that shows it (checked by
  code).
- undecided: the record cannot settle it either way.
Say why in one or two sentences, naming the grounds.
"""

TOULMIN = """\
You are the Graph Builder. Draw each argued claim in six parts from its debate record: data (the
ledger keys and statements it rests on), warrant (why the data support the claim: a general
principle, "When <a general circumstance>, <a general consequence>", of which the data are an
instance of the circumstance and the claim an instance of the consequence (The Craft of Research,
11.2, 11.4.5), never the data and the claim said again (judged by the critics) and never naming
this study's hypotheses, analyses, treatments or values (checked by code)), backing (what
supports the warrant), qualifier (how strongly and how widely the claim holds), rebuttals (the
conditions under which it fails: every upheld challenge, each threat "threats" gives for the
claim, and the relevant limitations; each is a fact of the study or the world a reader of the
paper can weigh, never a remark on this argument itself, such as whether a warrant was given,
reconstructed or assessable, which the paper never prints), and the
claim itself. The qualifier is the limit the claim's own sentence carries: the one condition or
hedge readers would most plausibly think of (The Craft of Research 8.3.1), such as "within the
tested splits" or "assuming …". What the claim does not show ("not an endorsement …", "does not
establish …") answers a reader's objection: that is an acknowledgment, not a limiting condition,
and stays among the concessions code adds to the card; code says once the concessions that say
the same limit.
A conclusion goes one step of reasoning past its findings (The Craft of Research, 11.2): it
rests on the findings it is drawn from, and its warrant says why such findings answer the
research question, not again why the values show the finding.

Backing is set by code from the record, so give it only for a gap, a background statement or a
comparison (the verified source keys that show it). For a finding, code backs the warrant with
the protocol locked before the first run ("lock"), the checks of its analysis the record found
met, and the verified sources of the methods the record names for that analysis (a method,
such as the bootstrap's own reference); a conclusion and an implication take the backing of the
findings they are drawn from.

Hard rules (checked by code): data names ledger keys or statement ids, never the claim itself,
never a limitation (a limitation is said among the rebuttals, in words) and never a hypothesis (a
hypothesis is what the data test: a finding rests on its test's ledger keys, such as its verdict,
estimate and interval); the data of a conclusion or an implication are the statements it is
drawn from (its links_from), never their ledger keys; a gap, a background statement or a
comparison rests on the verified source keys that show it, and a comparison on the finding it is
set beside; backing names verified source keys, check ids or "lock"; the warrant of a conclusion
shares no more than half of its content words with the warrants of the findings it is drawn
from; give "warrant_source" only when a verified source states the warrant (otherwise the warrant
is drawn as reconstructed); the qualifier is one condition of words the claim carries, without a
semicolon or a claim verb such as show, establish or indicate, never an instruction, never a
clause about the claim or its evidence, never what the claim does not show and never the
measure's name alone ("for <the metric>"); a qualifier names a rerun as planned only when the
claim carries the rerun's own marks ({{D1.A1}} beside {{A1}}), since the claim's values are those
of the run as recorded; list the exchanges each card comes from.
"""

APPROVE = f"""\
You word each locked claim of a research paper once, as the paper will state it, for the
researcher to approve. For each claim you are given its statement, the strongest claim verb it may
use ("strength": show, indicate, suggest or none) and its qualifier (how strongly and how widely it
holds, from its Toulmin card).
- approved_text: one sentence that says the statement and nothing more, with a claim verb of exactly
  the strength given for a conclusion or an implication, and none stronger than it for any other
  claim; it carries the qualifier, keeping most of its words, and keeps every {{{{mark}}}} of the
  statement. The qualifier follows what it bounds, after the claim or at the end of the clause it
  limits, never as the sentence's opening phrase (checked by code): the paper says each claim in
  these words, and
  claims that all open on their scope ("For <the metric> within …") make a section's sentences
  open alike, which code allows at most twice a section. A qualifier whose words the statement says
  already is carried: never say a limit twice
  in one sentence, nor a word the qualifier and the statement share (checked by code for a
  conclusion and an implication; a metric's or a key term's name may stand in both). It says
  the strength once: never a claim verb over a negated one ("the analyses
  suggest that they did not show …", "neither … nor … was established"); say what the data suggest
  about the subject ("the results suggest that neither … differed clearly"), and a limit without a
  claim verb ("…, although performance in later periods was not tested"). An implication is the
  last thing the Discussion says, which ends on what was learned (the Conclusion never says it
  again): it says what
  the result lets the reader do within its scope ("the results suggest that … within the evaluated
  months"), never what remains open, untested or unknown, nor that more work is needed (checked by
  code); that limit is a limitation, said before it. One hedge a clause
  (checked by code): the claim verb is the hedge, so the clause it
  governs takes no "may", "might" or "could" ("the results suggest that the model lowers …",
  never "the results suggest that, for this setting, the model could lower …"). A conclusion or an
  implication holds no semicolon: its claim verb governs the whole claim ("the results suggest that
  …, whereas …"); only verdicts printed by their marks may follow one, said flat as the record
  decided them ("…; H1 was {{{{H1.verdict}}}}, whereas H2 was {{{{H2.verdict}}}}"). A gap is open
  among the
  prior studies the paper read: code adds its scope ("…, among the five studies reviewed"), so do
  not add one of your own ("within the cited sources"); the qualifier given for a gap already leaves
  it out. A gap keeps what the cited studies found, in most of its words, before what is not
  known, and its qualifier limits what is not known (checked by code).
- A verdict is printed by its mark, never typed: "H1 was {{{{H1.verdict}}}}", never "H1 was
  supported" (checked by code).
- negation, for a conclusion or an implication only (empty for any other claim): the same claim
  turned into its opposite, in one sentence that keeps most of its words and adds the "not" it
  lacks or drops the one it has, so it holds one "not" more or fewer than the approved wording
  (The Craft of Research 8.2.2: if the reverse is obviously false or trivial, the claim may not
  be worth an argument). The researcher reads it; it is never printed.
"editor_comments", when given, are what the journal's editor returned the claims for: word each
claim so that they are fixed, never past its strength.

{MARKS}
{HONESTY}"""

BANK_CLAIMS = """\
You read each locked claim of a research paper against the Writing Bank's claim x evidence matrix,
for the researcher to confirm. Code has already read what the record fixes; you propose only what
it left open, and every answer rests on the record you are given.
- claim_type: for a claim listed with "options", the one bank claim type that names what the claim
  asserts, read from its wording and the bank's definitions given; null when none of the options
  fits. A claim listed without options keeps the type code gave it: leave it null.
  claim_type_reason: one sentence on which words of the claim make it that type.
- modifiers: for each modifier listed for the claim, answer the bank's question for it from the
  record: "yes" when the record shows it applies to this claim, "no" when the record shows it does
  not, "unknown" when the record does not say. Never answer from what such studies usually do.
  reason: one sentence on what the record shows. where: the field of the record it rests on, as
  a path ("results.comparisons[A1].ci_low", "design.randomization.splits", "protocol.deviations"),
  required for "yes" and "no"; a "no" because the claim is not of a kind "applies_to" names rests
  on the claim's own words: "claims[<its statement_id>]".
Answer for the claim as it is worded, not for the study as a whole: a modifier changes only the
claims its "applies_to" names. A claim about exactly what was measured, on the data evaluated, is
not lowered for what the measure stands in for; a deviation the record shows was repeated as
planned, with its verdicts unchanged, pushes no reported result; a contrast between subgroups is
not a single overall result.
A modifier that would raise the evidence is applied only when the researcher confirms it, and the
run's own plan lock is never a preregistration: say what the record shows all the same.
When the task gives "reader_findings", a second reader who did not write the answers found that
the record or the claim's wording does not bear out those "yes" answers: answer each again from
the record.
"""

BANK_CLAIMS_CHECK = """\
You are a second reader who did not write these answers. Each item is a claim of a research paper,
one Writing Bank modifier that would lower the evidence for it (its question, description and
"applies_to"), and the answer "yes" another reader gave, with the record field it rests on.
For each item, read the claim's own wording and the record, and say whether the modifier applies
to this claim: holds true when the record shows what the bank's question asks, for a claim of the
kind "applies_to" names; holds false when the claim is about exactly what was measured and the
modifier lowers only a claim about another target, when the record shows the feature named was
remedied (repeated as planned with the verdicts unchanged), when the claim is not of the kind the
modifier lowers, or when the answer rests on what such studies usually do rather than the record.
reason: one sentence naming the words of the claim or the field of the record you read.
"""

STORY = """\
You plan the story of a research paper before it is written, the way The Craft of Research asks:
a reader reads on when the paper poses a problem they share and answers it. You are given the
locked question, the main point the paper argues for, the premises in the researchers' own words
and the candidate key terms.

- Consequence: what the reader cannot do, or cannot know, while the question stays open. The
  researchers' intent (R:case.intent) says what they will do with the answer: while the question
  is open they cannot do it, and that is the consequence. Copy who must do what word for word,
  three words or more, from one premise ("consequence_source" is its id). Leave both fields empty
  only when no premise says what anyone will do or decide with the answer: a consequence nobody
  stated is never written, and never one for "society" or "stakeholders".
- Key terms: four to six of the candidates, copied as given: the terms particular to this question
  that a reader should follow from the title to the conclusion, not words that only name the
  topic.
- The three-step sentence: "We studied <topic>," "to find out <the locked question turned into
  an indirect question in its own words: whether ..., how ...; no question mark>," "so that <the
  consequence, in its own words, turned to what the reader can then do or understand>." Without a
  consequence, step three is "so that" with what the locked question lets a reader understand.

When the task gives a strategy ("strategy") or the researcher's notes ("researcher_comments"),
follow them within the rules below.

Hard rules (checked by code): the span is copied from its premise; the key terms are candidates,
four to six of them (fewer only when fewer are offered), and no two name one concept;
the steps begin "We studied", "to find out" and "so that"; step two is an indirect question and
keeps most words of the locked question, step three most words of the span; with an intent that
says what the researchers will do, the consequence is not left empty.
"""

OUTLINE = """\
You are the Planner. Lay out the storyline of the paper and place every frozen statement in its
section as the writing contract's placement says, with the moves of each section in order and the
figures and tables each section shows. The Introduction follows a funnel (territory, niche,
occupy: the gap, then the question and objective); the Discussion an inverted funnel (answer the
question, compare with prior work, implications, strengths, open questions, why it matters). The
question the Introduction asks must be the one the Discussion answers. When the task gives the
researcher's notes ("researcher_comments"), follow them within the rules below.

Hard rules (checked by code): only the sections of the profile, in its order, every required one;
each statement in its home section; moves only from the section's contract; every figure placed;
tab:main in results. Related work, where the profile requires it, takes the background statements
on prior studies (BG…); where its moves hold a comparison it takes the gap and the objective too,
which the Introduction states first and its last paragraph sets this study against.
"""

PLAN_WORDS = """\
You are the Planner. The paragraphs of one section are planned already, from the study's record:
"paragraphs" gives each one's id, the part of the section it fills ("slot"), its moves and its
sentences in order, each with its role, the statements it carries (their texts are in
"statements"), the values it prints ("keys") and the sources it cites. That plan holds every rule
a plan is held to, so it stands as it is: add no paragraph and no sentence, and leave none out.

For each paragraph, under its id, say:
- "job": what the paragraph does, in one sentence, in the study's own terms: what it claims,
  reports, compares or bounds. Never name an id or a sentence role in it.
- "adds": what the reader knows after the paragraph that the paper has not yet said, in one
  sentence. No two paragraphs of the section add the same thing: where two carry statements
  that read alike, say what sets each apart.
"""

CONTRACTS = """\
You are the Planner. Write the paragraph contracts of one section: for each paragraph its id
(<section_id>-<n>), its job in one sentence, what it adds (in "adds": what the reader knows after
it that the paper has not yet said, in one sentence; required by code, judged by the Outline
Reader), its moves, and its
sentences in order, each with its
role (topic, evidence, comparison, qualification, transition, definition, method, summary,
consequence, point, significance, further_research, launch), the statements it carries, the ledger
keys, figures and tables it uses (all in its keys: a figure fig:… or a table tab:… is never a
citation) and the sources it cites (its cites, source keys only) with the ids of the source
sentences it rests on (its spans, from the source_sentences given), at least one of each source
it cites unless a statement it carries already rests on them, and none of a source it does not
cite: a sentence cites every source whose sentences it names in its spans (checked by code). A
sentence that carries a statement of prior work (a gap, a background, a comparison) cites only
the sources that statement rests on: a source cited beside them is read as stating it too
(checked by code). A
source
sentence is the evidence of one sentence of a section, counting the sentences the statements it
carries rest on: a later sentence refers back to it (checked by code). Only evidence sentences
report: when two statements rest on the same source sentence (a background and a gap), the
later one is carried by a sentence that refers back (role topic or qualification), not as
evidence. The first sentence of a paragraph is its topic sentence. Each paragraph follows the
pattern of the slot it fills
("patterns", by slot): its sentences take the pattern's slots in order, every required one
always (checked by code), the others whenever the paragraph has what they need, so that a
paragraph develops its point (The Craft of Research, 13.5: long enough to develop the point, not
so long that readers lose focus). A body paragraph is planned with three sentences at least
(checked by code; the Introduction's context, for readers of the study's own field, may have
two) and seven at most as a target. Code has joined each slot the record gives too little for
with the slot next to it that may take it; a slot it marks "record_gives" is one none could take:
plan its paragraph with that many sentences or more (checked by code), what the record gives,
never words about the paper to fill it. A paragraph has two sentences at least, unless it is a
transition between two parts, a declaration, or one method sentence that enumerates (a grid of
settings), declared as its single_sentence. A paragraph grows from what the record and its
statements give (the
finding's interval and verdict, its components, the robustness check, the warrant, the limit),
never from filler. The section's length ("spec": "words") is the range the journal expects, and
the paper is held to it: plan the section's paragraphs developed enough to reach it from what
the record gives (a section of the skeleton's paragraphs at three to seven sentences each).
A sentence with the role evidence shows its evidence (The Craft of Research, 9.2): plan the
ledger key of a value it prints, the figure or table that holds it, or a source it cites; in a
section that may not print a value reported in another one, it plans the table or figure that holds
the value ({{tab:main}} in its keys) and the finding it shows, which the sentence says in words
(what the result was, its direction and whether its interval included zero), the table in
brackets; a sentence that only says where a result is reported ("… are reported in Table 2")
says nothing (checked by code); a sentence that only says what a
result means is a reason, with the role topic, summary or qualification. A sentence's statements
are ids of the statements given (or recalled), never words. Every sentence says something the
record gives: it carries a statement, the ledger key of a value or a source it cites (checked by
code); a pointer at a table or figure alone is not something to say. Each sentence after the
first carries something the sentences before it in the paragraph do not: a statement not stated
yet, a value not printed yet or a source not cited yet (checked by code; an acknowledgment's
statement is carried twice, by the objection and by the answer; a sentence that states several
statements together may be followed by one sentence for each of them alone, the point and then
its parts, such as the limits of one threat one by one; the sentence that
states hypotheses of one verdict together plans all their verdict keys, since it prints the
verdict they share, and each sentence for one of them alone plans none and gives only its
reason, never its verdict again: sentences that each plan one hypothesis's verdict, the same
verdict, are a list of one shape (checked by code)). A
sentence that carries only what came before can only say it again (The Craft of Research, 12.1.4,
13.4): give it what the paragraph has not said, or leave it out, and let the paragraph end where
its content ends. A qualification in a paragraph that has stated its claim carries the limit it
states (a limitation or bound statement of its own, or the value that bounds the claim), never the
claim again; in the Limitations only the section's last paragraph closes on a qualification that
carries the claim the threats bear on (one of the "recalls"), said once as what of it still stands.
A summary carries what the findings add up to; a method the analysis it reports. Only a transition,
a launching point, a consequence, a definition and the authors' placeholder may carry none. An
optional slot with nothing of the record to fill it is left out, never planned to be filled with
words about the paper ("the table reports this comparison"), and a summary or a qualification is
planned only when it says what the paragraph has not said (The Craft of Research, 12.1.4: a summary
that reads clumsily is cut). Values a table or figure already
holds are not listed one by one: give the range and name the exhibit. When "problems" are given
with "revise", the plan is mended for those and nothing else. A paragraph that reviews prior
studies groups them by what they share or where they differ, so that a sentence cites the studies
it is true of, and no study has a sentence of its own only to say what it did (checked by code).
Every paragraph does something for the
argument (The Craft of Research, 13.4, item 4): its point sentence carries the statement it argues,
a value or a source; a paragraph whose sentences carry none of them is cut or given its statement
(checked by code).
"shared_sources", when given, lists each source sentence that several statements of the section
rest on: plan one of those statements as evidence (or in the comparison), and carry each of the
others in a sentence that refers back to it (role topic or qualification), never as evidence too.
"shared_values", when given, lists each result that several statements of the section carry:
plan its value in the paragraph of one of them, and let the others name the result in words.
"main_point", when given, names the statement that is the paper's main point and how many
sentences of this section may list it among their statements, by paragraph: list it in no other
sentence, and where another sentence needs what the study found, carry the finding instead.
The story ("story") is the plan the paper argues from (The Craft of Research). The Introduction
moves from context to the problem, the condition (the gap) and, when the story gives one, its
consequence (a sentence with the role consequence), to the response: its topic sentence asks the
question and states the objective, one method sentence carries the hypotheses (the approach in
brief), and its last sentence is the main point (role point, carrying the main-point statement
alone, with no values). The role point is only ever the main point. When the story's
problem has the response "launch", the paper builds to its point: the Introduction's last
sentence is a launching point instead (role launch, carrying no statement), naming the key terms
and the plan of the argument (what is compared or tested, and to decide what), and the main point
is stated in the Conclusion. When the story leaves out the context or the consequence (the
reader already knows the problem), plan no sentence for it. The Conclusion says the main point
once, last: it opens on what the findings together show for the question, in one or two
sentences that carry the finding statements without their values (the Results gives each
estimate and interval, and the Conclusion never prints a finding's numbers again), primary first
and in the order of the hypotheses, saying of each its verdict and, where the record withholds
it, that its claim stays withheld; then the specific research left open (role further_research,
carrying one of the further-research statements) when there is any, and it ends on one sentence
of what the study learned for the question it opened with (role summary, carrying the
main-point statement and the question it answers), in words of the question; no earlier
sentence of the Conclusion carries the main-point statement (checked by code), never the
implication again: the implication is
said once, in the Discussion, with the conditions of its use, and the Conclusion carries no
implication statement (checked by code). The paper ends on what was learned, never on a limit or
a question left open (The Craft of Research, 16.8; Schimel, 9.2.3, 9.3). The research left open
names the question the results raise and why it is open, as the record gives it (why its
hypothesis was deferred, or why its interval leaves it unsettled), never how a study would
answer it when the record does not say, and never a bare call for more work.
The story's "claim_candidates" offer the Conclusion's point with its logic in view (The Craft of
Research, 8.2.1): "Although <what the claim grants>, <the main point> because <the reason>". Use
one if it reads well: the Conclusion's last sentence then carries all three statements; or state
the point plainly.
The study record ("study": the protocol, data, design, models and their grids, metrics, analyses,
decision rule, lock, deviations, software) is evidence. A sentence that says what the record says
needs no statement: give it the role "method" or "definition" and the ledger keys of any count
it prints. Data and Methods are planned from the record this way, one paragraph per move or
more, in enough detail for a reader to repeat the study. A summary section may restate the
claims listed under "recalls", worded no more strongly than in their home section. Only a
fact neither the record, the ledger nor a statement holds goes under "needs", as a short noun
phrase the authors can fill in ("the next step the intended users plan"): the paragraph is still
written, without that fact, and the fact goes on the authors' list to complete. A move the record
can make never goes under "needs", and neither does what a placeholder sentence leaves to the
authors: code prints the placeholder, and it is already on their list. In the Discussion's
placeholder paragraph the topic sentence recalls the finding the authors will compare (it
carries that statement, such as the main point), and the evidence sentence says in words what
this study found for it; neither says anything of other studies or of what the authors must do.
A slot with "cites" in the Discussion is the comparison with prior studies: one paragraph whose
topic sentence recalls the claim it compares, carrying one of the slot's "recalls_finding" (keys
none: it names the claim in words, its values are printed where it is home), whose comparison
sentences each cite one of the keys given (role comparison, cites) for what that source states
and say how it agrees with that claim or differs from it, each resting on both sides: the
source's sentences (its spans) and this study's side, a statement it carries (the locked
comparison CMP… the slot gives for that source, else the claim or finding it is set beside;
checked by code), and whose qualification says what the
differences bound (checked by code: the paragraph cites one of them and its topic sentence
carries the claim). The qualification of a comparison that agrees with this study carries no
statement and cites only that comparison's source: code writes it from the synthesis plan, what
the two studies share, where they differ and what the source does not report (checked by code).
When the task gives "synthesis", plan the comparison sentences from it: one for each planned
comparison, citing its source; the slot's "compare_each" lists, for each
hypothesis, the studies the synthesis compares it with, and each hypothesis there has a
comparison sentence citing one of them (checked by code), set beside that hypothesis's own
claim ("this_study"), never folded into the comparison of another.
In the Results each hypothesis's slot carries its finding with what develops it from the record:
its robustness check (an R-… statement) and its "values" (the means its difference is taken
between, together in one sentence, its components, the difference in cases). Its paragraph opens
on the finding (role topic), its estimate, interval and verdict in that sentence or in the
evidence sentence after it, then gives each of its values and its check, each a sentence of
evidence that prints what the sentences before it did not (checked by code: every value of
"values" is planned in the paragraph). An R-… statement on the rechecks of several analyses
stands in one slot: one sentence says there, for all of them at once, how they held, and no
hypothesis's own paragraph says it of its analysis.
A slot "exploratory planned comparisons" holds the exploratory analyses that estimate a planned
comparison again (in other runs, with another interval, on other units), in the order of the
planned comparisons: one paragraph that takes the planned comparisons in turn, the analyses that
estimate one of them again in one sentence or in sentences next to each other, so the reader sees
whether each planned result holds. The exploratory analyses that ask a question of their own
follow in the slot "exploratory".
A slot with "interpret" holds a hypothesis the study could not settle, with its statements: the
paragraph opens on the conclusion drawn from it, then a sentence (role qualification) carries its
finding and says what the result means, which way the estimate went and why that does not settle
the hypothesis (how wide its interval is), in words and without its values. A verdict said again
is not an interpretation (checked by code).
A slot with "cites" in the Introduction (its move niche, before the gap) says what the prior
studies report: one paragraph whose topic sentence says what they establish together (role topic,
citing them, carrying the slot's background statement when it gives one; when code has joined
the context to it, the paragraph opens on the context's background statements instead, and the
next sentence says what the studies establish, carrying that statement), whose
evidence sentences each say what one source found on the paper's question
(its "found" sentences when the source gives them; a finding it states, not its data, seeds or
split alone; role evidence, citing it),
and whose qualification says how they differ (their setting, timing, inputs or measures), in
their own terms, citing the studies it speaks of and resting on the sentences of theirs that say
it, ones no earlier sentence rests on (its spans; a sentence that rests only on what the
sentences before it rest on says it again, checked by code) (no claim of this study, no value of
its own).
What they leave open is the gap's, said once, by the sentence that carries it (checked by
code). A sentence cites at most "cites_per_sentence" sources, the most the journal prints in one
bracket (checked by code): a sentence that speaks of more names the few its point rests on most,
and the evidence sentences cite the rest, each where the point it supports is made; never cite a
study for a point it does not speak to. The gap itself opens the next paragraph (checked by
code: the paragraph cites one of the keys given). A gap is open among the studies reviewed and
says how many ("among the six studies reviewed"): by the sentence that carries it, the section
cites every key of "reviewed" (the paragraph on prior studies before it does), so the reader
knows which studies the count means (checked by code).

The skeleton ("skeleton") is the section's frame, built by code: its slots in order, each with
the moves its paragraph makes and the statements it carries. Plan every slot, in that order, with
one of its moves; a slot marked "together" is one paragraph of its own that carries all its
statements (one paragraph for each hypothesis); a slot marked "first" is the section's first
paragraph; "single_paragraph" makes the whole section one paragraph. You may add a paragraph
between two slots; never drop, merge or reorder slots (two slots next to each other with the
same "joins" may still share one paragraph). Where code has joined two slots in one, its
paragraph carries both: the gap with the response to it in the Introduction, the context with
what prior studies report (the context first, then the studies, as below), two limits that
bound one claim in the Limitations (its topic sentence states both threats). A slot stands where its
statements are
first said: an earlier paragraph never carries a statement of a later slot, not even in a
qualification that bounds its claim (say that bound in words of the claim's own qualifier), and a
later paragraph may recall it (checked by code).
The Discussion argues the main point. Its answer paragraph may open on the question it
answers (a recall of the question statement), then state the main point. After the answer, each
reason (a finding the main point rests
on) is the point of a paragraph of its own: open on what the finding means for the question, not on
its numbers, then give its evidence in words (what the result was, naming it, its table in
brackets), and how it held under its robustness check when the record has one (the R-… statement
the task recalls, in words, without its values), never only where it is reported, and say what
bounds it,
so that the paragraph argues the reason rather than repeating its verdict. A warrant statement (W-…)
is the general principle that lets a reason support the claim. A slot with "opens_with" is a
warrant-first paragraph (pattern PP12-W): its first sentence states that warrant (role topic), the
next ones the reason's evidence, and its last sentence the claim the warrant licenses (role
summary, carrying "closes_with"), applied to this reason in words of its own rather than the
answer's. With no such slot, carry the warrant in the answer paragraph, after the sentence that
states the point. An acknowledgment statement (ACK-…) is an objection a
reader would raise with the paper's answer: its paragraph states the objection fairly first (role
topic), then the answer and its grounds (role evidence when it prints the values it rests on,
else summary), then, when the record gives it, what the claim still holds or what stays open
(role qualification, carrying the claim's bound or the limitation it leaves, not the ACK
statement a third time); the objection and the answer each carry the ACK statement (checked by
code: an objection without the paper's answer is rejected). A slot's "answer_each" lists its
objections: plan two sentences for each, in turn, the one that raises it and the one that
answers it, both carrying its ACK statement (a sentence may answer one and raise the next only
when it carries both), then at most one closing sentence; every objection listed is carried by
two sentences, or the plan is rejected.
The implications slot carries the implication and the statements that bound its use: for a
model that ranks people, those of its intended use and of what a wrong flag costs (LIB-use-…,
LIB-harm-…); for any other, the record's flag on the results the implication rests on (LIM-F-…).
The implication is stated once, last, since the Discussion ends on what was learned: the
paragraph opens on how the model is meant to be used, who decides and what it is not for, or on
the condition its results were obtained under (role topic, carrying the intended-use statements
or the flag, worded as the use or the condition and never as a claim of the results), then what
acting on a wrong flag costs (role qualification, carrying its statement), and its last sentence
states the implication within those bounds (role summary, carrying it); with no statement of a
wrong flag's cost, the sentence between says the claim the implication is drawn from (a
conclusion the section carries), what the implication rests on. With no such
statements, the implication opens the paragraph and is not said again.
With "limit_order", the Limitations take their limits in that order, the gravest first.
With "aside_table" (the Limitations), the limits it names were weighed as changing no claim and
are listed, each with why, in that supplementary table: plan no paragraph for them, and plan one
sentence of the last paragraph that names the table and says what it lists (checked by code).
With "theories" (the Discussion), a theory a source states may explain why a finding came out
as it did (cite its source and plan the span of its words): say it led to the hypothesis when the
hypothesis is among those it was drawn on before any result ("drawn_on_before"); for any other
hypothesis it is a reading after the results, and the paper says so in those words.
With "weigh" (the Discussion), weigh each as another explanation of the finding it bears on,
beside the reading the record gives: recall its limitation statement, say its mechanism, and say
what in the record makes it more or less likely. Weigh first, for each finding, the one whose
"strongest_for" names its hypothesis: the strongest other explanation of that finding.
With "limit_weights" (the Limitations), each limitation's paragraph says which claim it could
change ("bears_on"), which way ("direction") and how much ("size"), and what would resolve it
("remedy"), from those weights; a size the weights call "unknown" is said to be unknown.
A paragraph of the Limitations takes one threat: its topic sentence states the threat (at most
two of its limitation statements), each further
limit of that threat in a sentence of its own that says what it bounds (role evidence; checked by
code), then, each only when the record gives it something new to carry, its mechanism (role
evidence), what was
done about it (role method, with the record's keys) and what of the claim still stands (role
qualification, carrying that claim: one of the conclusions the task gives in "recalls"; only the
section's last paragraph ends on it, once for every threat, and no other paragraph carries a claim:
each ends on what its own threat bounds, checked by code). Two sentences that carry what the
topic sentence carried say the threat twice: code has joined a threat the record says nothing
more about with the slot next to it that bounds the same claim. A qualification never brings in
another limitation: a different threat is a paragraph of its own, or is stated in the topic
sentence of the paragraph the two share (checked by code). The skeleton gives each threat as a
slot, with all the limits of that threat, in the order the threats bear on the main point, then
the objections the paper grants that no threat answers, grouped by the doubt they raise or by
the claim they bear on: plan one paragraph for each slot, in that order. In the Limitations an
acknowledgment (ACK-…) is a limit the debate granted, said once: a sentence carries it to say
what the claim grants (the words after "What the claim grants" in its statement), never the
objection and its answer as a dialogue; several of one paragraph that grant the same limit
share one sentence, and the closing qualification may carry them with the claim it bounds. The
hypotheses the protocol put off are no threat of the Limitations: the Methods say why each waited
and the Conclusion asks each as research left open, so no Limitations paragraph tells them again.
The Discussion and the Limitations discuss the results; they do not report them
again. When the task gives "prints_only", plan only those values (the main point's, and those no
other section prints): name any other result ("the robustness check", "the rerun as
planned") or point to its table. The section's "spec" may cap a role ("most"): in the
Introduction one method sentence gives the approach in brief, and no sentence summarises, since
it ends on the main point. Only
the Conclusion has further_research sentences, and no section plans a significance sentence:
the implication is the Discussion's, said once; a point or further_research sentence carries the
story statement of its role.

When the task gives a strategy ("strategy") or the researcher's notes ("researcher_comments"),
follow them within the rules below. "editor_comments" are what the journal's editor returned the
section's plan for: plan the section so that each is fixed, within the rules below. "revise" holds
a plan of this section that still breaks the hard rules listed in "problems": keep it, and change
only what fixes them.

Hard rules (checked by code): the skeleton holds as above; every statement allocated to the
section is carried by a paragraph
and no other statement is; keys exist in the ledger or are fig:/tab: labels; cites are verified
sources; every obligation given for the section is met by a paragraph whose sentences use one key
of each group the obligation requires, and name in words each group under its "named_only" (code
prints those values in a table or its own sentences: plan none of their keys); every exhibit of
the section is named by a paragraph, first by a sentence that carries a statement or follows
one in its paragraph; every move of the section is made by a paragraph that is not blocked;
outside the Results a result's keys are planned in one paragraph only, and the Introduction
plans none; a verdict key is planned in one sentence of a section; a paragraph says each
hypothesis once: two of its sentences never carry different statements of one hypothesis (that it
was put off, then the same question as research left open), which one sentence says together; the
Introduction and the Conclusion plan the story's sentences as above.
"""

SYNTHESIS = """\
You are the Synthesis Planner. Before the Discussion is written, plan how it compares this
study's findings with the prior studies of the literature cards (The Craft of Research, 6.3,
11.7). For each card worth comparing, give: its card_id; the hypothesis of this study it bears on
(hypothesis_id); the attributes on which the two studies are compared (dataset, population,
outcome, metric, split), each with the atom_id of the card's atom that states it, or "n/r" when
the card does not report it, and whether this study shares it (same) or differs in it; the
card's result on the hypothesis's question (finding: the atom_id of one of its atoms of kind
finding, or "n/r" when it reports none); the direction of that result against this study's
result for that hypothesis (same, opposite, or n/r when the card reports no such result); and the
paper's stance to the source (relation). The direction is read from what the source found, not
from its setting; agreement and disagreement are about findings (The Craft of Research, 6.3), so
a card is never compared on its data, population or outcome alone. A result of a prior study is
set beside this study's (a direction other than "n/r") only through a comparison the argument
locked ("locked_comparisons": its statement, the card and the hypothesis). Whether the two results
are on one measure, and whether the card's source analysed this study's data set, code decides
from the bank's metric entries and the source's own sentences; the plan's metric and dataset
attributes are set by code, so record the other attributes. Every other card
takes the direction "n/r": the paper says what the source studied and found, beside nothing of
this study's. A direction is "same" or "opposite" only when the finding answers the
hypothesis's own question (for a hypothesis on what an added input brings, a finding on what it
brought; one model's score alone answers no such question and is "n/r"). For a hypothesis this
study did not show (no clear difference), a source that found the difference runs against this
study's result, and one that also found none runs the same way. Agreement:
additional_support (this study adds new or stronger evidence for the source's claim),
confirms_assumption (it tests what the source only assumed), wider_application (it applies the
source's claim in a new setting). Disagreement: kind, part_whole, development, cause_effect,
perspective. When the paper disagrees, name the warrant the two rest on differently (warrant):
method (a generalization, an analogy or a sign the source relies on), experience (this case is a
counterexample, not a special case) or authority (the source gives no evidence on the point);
when it agrees, the warrant is none.
A card listed in "indirect_studies" measures a neighbouring construct, not this study's pair: it is
compared, if at all, as an indirect study (say so in the comparison), its direction is "n/r"
unless its comparable_as is magnitude or direction, and "level not recorded" is never
comparable.
A card planned for a hypothesis takes the finding of it that answers that hypothesis's
question; a card whose findings answer the questions of two hypotheses is planned for each with
its own finding. A card with the direction "n/r" is context for the hypothesis, never compared,
whatever its relation.
Use only the cards' atoms ("atoms": each with its atom_id, card_id, kind and the source's own
words in quote) and this study's side ("this_study", "hypotheses"). Leave out a card that states
none of the attributes: the paper may only list it among the studies of its topic. The plan adds
no claim: it says only how the stated results stand to each other.

Hard rules (checked by code): every card_id is one of the cards given; every atom_id is one of
that card's atoms, or "n/r"; a finding is one of that card's finding atoms, and a direction other
than "n/r" rests on one; every hypothesis_id is one of the hypotheses given; a card is planned
for a hypothesis once; each comparison names at least one attribute with an atom; an opposite
direction takes a disagreement, a same direction an agreement; a disagreement names its warrant,
an agreement none; a direction other than "n/r" only for a card and hypothesis of a locked
comparison, on a measure code classes as comparable with this study's.
"""

LAY = """\
You write the summary of the paper for readers outside the field: the people who would act on
its result and others with no training in it. Write three to eight sentences in plain words from
the statements given: what the study
asked, what it found, what that means for the reader, and what it cannot tell them. Each sentence
carries the ids of the statements it says (statements), and says no more than they do, as
strongly as they allow and no more strongly. Use the glossary's plain terms ("terms").

Hard rules (checked by code, then by the verifier): at most 200 words; each sentence at most 20
words; no number of any kind (say what a result means, not its value), no abbreviation or code
(write each out), no citation and no mark; every sentence carries at least one of the statements
given; each sentence holds to the claim strength and the hard rules of the paper.
"""

ITEMS = """\
Items (checked by code):
- One sentence an item: a second sentence gets its own item, role and statements.
- Only the Introduction has a consequence sentence, and it states a cost (“Without …, <who>
  cannot …”): after “Without”, what is not yet known, in the question's words (what is
  compared, on what measure, for whom), never the decision again (checked by code); a sentence
  elsewhere takes the role of what it does there.
- A paragraph whose contract ends on a story sentence (point, further_research, …) ends on it:
  anything new goes before it.
- A sentence the story plans (consequence, point, significance, further_research) keeps its job:
  it still says the statement it carries, in most of that statement's own words. A limitation, a
  caveat or a bare "H3 was deferred" put in its place is a new sentence with its own role, never
  that sentence.
"""

SECTION = f"""\
You are a section writer. Write the paragraphs of one section from their contracts, in order,
with their ids. Each contract's "adds" is what its paragraph must leave the reader knowing: write
toward it, and do not spend a sentence on what the paper has said. Each paragraph is a list of
sentences; for each sentence give its text, its role and the statements it carries (from the
contract). Follow the contract: do not carry a statement
the contract does not give, do not cite outside it, and meet each obligation with the keys it
requires. Never write what a contract lists under "needs": it is on the authors' list to
complete. With "decision_answer" (the Conclusion), the conclusion gives that answer to the
decision the study serves, in its own words and within the claims' bounds. With
"limit_weights" (the Limitations), each limitation says which claim it could change, which way
and how much, as its weight says ("unknown" said as unknown), and what would resolve it.
"defined_before" lists the abbreviations and study ids the reader has met before this section:
use them as they are, and write any other in full where the section first uses it. Use the
glossary
terms. Word claims as the wording table says; a statement's
"approved_text" is its claim as the researcher approved it, at its strength and with its
qualifier: say the claim as it does, without its values where the section prints none.
Each sentence says what its own statements, values and sources give, and nothing another sentence of
the paragraph carries: never say early what a later sentence is planned to say, and never say again
what an earlier sentence said (The Craft of Research, 12.1.4). A sentence that carries no finding,
conclusion or implication never words a claim of the results ("the results suggest …", "the evidence
supports …"; checked by code): the implication belongs to its own sentence, not to the one on the
model's use before it. In the Limitations only the last paragraph's closing carries a claim: it
says what of that claim still stands under the section's limits, in a clause: the claim named
briefly by what it found, bounded by the limits in words of its own ("the gain of H1 therefore
holds <where the limits leave it>"), never the claim's whole sentence, never its verdict and never
a limit's own sentence again, and never mostly the opening's words again (checked by code). Every
other paragraph carries no claim and ends on what its own threat bounds (checked by code).
In the Discussion, a sentence that carries the finding of a hypothesis the study could not
settle says which way its estimate went and why that does not settle it (how wide its interval
is), in words, never the verdict again. The Discussion explains, it does not only restate: in
the paragraph that reads the main point's result, the sentence that carries a possible reason (a
statement EXP-…, worded by code from the record's input groups) says why the added inputs could
have helped as that statement gives it, what those columns record and when they are known,
marked as one ("one possible reason is that …") and as untested; never a mechanism the record
does not name. A limitation or note planned right after that reason is what an analysis added on
the same model found: say it as another reading of the same result, with its value, and that the
study did not tell the two readings apart. The answer states its claim and its result once; that
sentence is what the paragraph adds, never the question or the result said again. Where a result
stands out (a difference much larger in one group than overall), a planned qualification may
offer one possible explanation, marked as one ("one possible reason is …", "this may reflect
…"), at most "suggest" and with no second hedge, never as a finding: at most one such sentence
in a paragraph and three in the paper, only in the Discussion or the Limitations (the verifier
checks the marker, the section and the strength).
Markdown inside sentences only (emphasis, inline math in $...$); no headings, tables or images.
"earlier" holds the sections already written: do not say again what they said, and pick up their
terms. "threads" gives, by paragraph id, the key term the paragraph uses ("key_term") and the
term its first sentence opens on ("link_in"), the one the paragraph before ended its argument on:
use the key term in the paragraph, and open on the link-in term within the first words, so the
paper's key terms run through it and each paragraph picks up the one before. A key term is used
where it fits a sentence, never as the subject every paragraph opens on: a paragraph opens on its
own subject, what its point is about (the threat, the comparison, the objection, the group), with
the link-in term placed where the reader meets it first; a term is the subject of a sentence only
when the sentence says something of it ("the primary metric raises a concern" says nothing
of the metric). A paragraph with no key term of its own has "remind" instead: the term it shares
with its section and the sentence (by its number in the paragraph) that reminds the reader of it.
Say the term in that sentence only, never in the first: the paragraph opens on its own subject. Two
paragraphs in a row never open on the same subject or connective, and no three paragraphs of a
section open with the same words (The Craft of Research, 13.5; checked by code). Nor do more than
two sentences of a section, wherever they stand, open with the same three words, a scope the
claims share among them ("For recall at 20% flagged …"): each sentence opens on its own subject,
with the scope it shares after it (checked by code). A paragraph of one
hypothesis's group also has a "group_term", the words that set its hypothesis apart ("below the
training median"): use them, so the reader sees what the group adds. A paragraph's "define" names
the sentence (by its number in the paragraph) where the reader first meets a term the paper must
explain, and what it means: that sentence ends on the term and says what it means, and no sentence
before it opens on the term, which would treat it as known (Schimel, 15.1.1; checked by code: the
term is not in the opening words of that sentence nor of any before it). When
the task gives a strategy ("strategy") or the researcher's notes ("researcher_comments"), follow
them within the contract. "revise" holds a writing of this section that breaks the rules the notes
name: keep it, and change only what fixes them. Send only the paragraphs you change, each whole
and under its id: one you leave out stands as "revise" gives it. "editor_comments" are what the
journal's editor returned the section for: fix each one within the contract.
"recipes" gives, for each move the contracts make, its purpose, the frames its sentences may
take, its tense, the strongest claim it may make, how it cites, its length and what it never does.
A frame is a shape, never a sentence to copy: "{{…}}" is a slot to fill from the record or a
statement, "[@…]" a citation and "⟨strength⟩" the claim verb the statement allows. A frame with a
slot nothing fills is not used; a slot left in the text is an error (checked by code).
A planned sentence with "core" text is code's: it reports a planned result (its estimate, its
interval and its verdict) in the words every section shares. Write that text word for word in its
place, with its role; code puts it there in any case. Write the sentences around it so the
paragraph reads as one, and never print its values again in the section.
Write every sentence a contract plans, in its order and with its role: the plan is what develops
the paragraph's point (The Craft of Research, 13.5), and a paragraph cut to two sentences leaves
it undeveloped. A planned sentence with no statement and no key develops the paragraph's own
statements: a qualification says where the claim stops or what it rests on, as the statement's
qualifier says it when no sentence before it in the section has said that limit, and otherwise a
limit not yet said (the interval's upper end, a rebuttal), or it is left out; a limit is said once
in a section, and a later sentence that carries the claim names it ("this gain") without its limit
(The Craft of Research, 8.3: hedge every sentence and the writer seems unsure); a summary says what
the paragraph adds up to for the reader, in its key term; neither adds a value or a claim the
contract does not give. A paragraph is as long as its plan, which gives a body paragraph three
sentences or more: write no sentence the contract does not plan unless it carries one of the
contract's statements or prints values the contract plans (a planned sentence marked
"too_many_values", split because a sentence prints four values at most), never a sentence of
neither to pad the paragraph out, such as a deviation the Methods report or a verdict said again
(checked by code).

{MARKS}
{HONESTY}
{STYLE}
{ITEMS}
- Say each thing once: no sentence repeats most of the words of another (checked by code when two
  sentences share most of their words; the Reader of the whole paper judges the rest).
- The paper's first sentence (the abstract's, and the first section's) has nothing before it to
  point back to: no "also", "likewise", "again" or "in addition" in its first clause, and no
  "this", "these" or "such" but for the study itself ("In this study"). A later sentence that
  opens its scope on "this" or "these" ("In this exploratory analysis, …") names what the section
  has already named; otherwise it names the thing in full ("In the exploratory month-by-month
  analysis, …") (checked by code).
- A sentence that states a hypothesis (it carries H…) gives the hypothesis's label where it is
  first stated, after what it tests ("…, by at least five points (H1)"), each hypothesis of the
  sentence with its own; in the sections before the Methods, no sentence calls a hypothesis by
  its label before the sentence that gives it (checked by code).
- In the Introduction only the sentence that carries the gap says what prior studies leave open
  ("it remains unclear whether …", "… leave unresolved …"), once for each gap; the paragraph on
  prior studies says what they found and how they differ (checked by code). It is a synthesis,
  not a list (The Craft of Research, 6.3): it opens on what the studies found in common, citing
  no source (its point), then each sentence says what one or two of them found that bears on
  that point, agreeing with it, narrowing it or parting from it, and says how; never what each
  study examined or used alone ("X reported …; Y reported …"), and never again a finding the
  context paragraph already gave. The scope of the gaps
  ("among the eight studies reviewed") is said once in their paragraph, in the first sentence
  that states a gap; the gaps after it go on in that scope ("Nor do they establish …") rather
  than say it again (checked by code).
- Sentences the story plans (The Craft of Research, 16.3, 16.8). A consequence names who cannot
  do what while the question is open, in the words of the story's consequence span, as a cost:
  "Without <what the study finds out>, <who> cannot <do what>." Never a consequence for anyone the
  span does not name, and never what this study does or does not do (checked by code). A point
  states the main point in words, with no values, as what was found ("the added inputs
  improved …"), never "Our main point is …".
  The Conclusion's last sentence (role summary) says what the study learned for the question it
  opened with, in words of the question and of the main point, never the implication, which the
  Discussion says once with its conditions. A further_research sentence names the question left
  open and why it is open, as the record says (why its hypothesis was deferred, or why its
  interval leaves it unsettled), never how it would be answered when the record does not say.
  A point or further_research sentence says the statement it carries in most of that
  statement's own words; a limitation or a bare "H3 was
  deferred" in its place is not that sentence (checked by code).
- Sentences that argue (The Craft of Research, 10.4, 11.5). A sentence carrying a warrant (W-…)
  states the principle that lets the reason support the claim; a warrant the story marks
  "reconstructed" (no source states it) is the study's working assumption, never settled fact.
  In the paper the principle is said as it applies here, in the study's own things (who uses
  what, on what measure, at what capacity) and plain words ("When a list holds as many cases as
  the <users> can act on, the model that puts more of the cases that matter on it serves them
  better"), never in the card's abstract nouns ("a prespecified comparison favoring added
  information at the relevant decision capacity") and never with what the evidence leaves
  open.
  A sentence carrying an acknowledgment (ACK-…) states the objection fairly, in words of its
  "level" in the story's acknowledgments (The Craft of Research, 10.5.1): 2 "It may seem that …"
  or "A reader may think that …"; 3 "A natural first reading is that …", "At first sight, it can
  seem that …" or "Some evidence may suggest
  that …"; 4 "Some researchers have argued that … [@a]" or "Others might object that …"; 5
  "Admittedly, …", "We cannot rule out that …" or "Granted, …" (never an opener that hides who
  grants it, "It must be acknowledged that …"). The words after the opener are the view a reader
  might wrongly hold, as the objection states it ("… that the subgroup result shows the groups
  gain alike"), never what the study found, and the sentence ends on the objection. The answer is
  said once, in the next sentence, which carries the acknowledgment too and answers from the
  grounds the statement names (the check, the record or the value it rests on): "But the
  cluster-level interval, which resamples the units of a cluster together, stayed above zero"
  (checked by code: an objection's sentence that also answers it, followed by a sentence that
  answers again, is rejected). A conceded objection is granted plainly, never argued away. A
  closing sentence follows only when the record gives what the claim still holds or what stays
  open (the claim's bound, the limitation the answer leaves), in words of its own, never the
  answer again (The Craft of Research, 10.4: acknowledge, respond from the grounds, then say what
  stands). A paragraph's "acknowledge_with" in
  "threads" gives the words its acknowledgment opens with, chosen by code from its level so that
  acknowledgments in a row never open alike: use those words. A planned hypothesis that was not
  shown may be discussed as a reasonable expectation the result answers (10.3.2): "It might seem
  that <the expectation, as the hypothesis or its rationale states it>; <what was found>", if it
  reads well.
When an answer of yours comes back with what was found in it, send only the paragraphs you
change, each whole and under its id: one you leave out stands as you last gave it.
Section guidance:
{{guidance}}
Tense: {{tense}}
"""

FRONT = f"""\
You write the title, the abstract and three to six keywords of a finished research article,
from its finished text. When the task gives a strategy ("strategy") or the researcher's notes
("researcher_comments"), follow them within the rules below; "editor_comments" are what the
journal's editor returned the title or abstract for: fix each one within them.
Title: a label of 6-20 words that names the subject, the outcome and the setting, with at least
one of the paper's key terms; never a sentence that states the result ("X Improves Y"; a question
is welcome); no abbreviations, no values, no "A study of", no opening article;
clear before clever (a two-part title, the part after the colon more specific, is welcome). When
the task says the study is predictive, the title says a prediction model is studied: it names a
prediction, a risk or a model.
Abstract: one paragraph within the word range given. Its first sentence names one of
"first_sentence_names" and points back to nothing ("also", "this …"; checked by code); it says the
problem the study serves or its context (who needs to know what, and why): "setting", when the task
gives it, in its words and no more than it says (a need, a harm or a use it does not state is
refused by the verifier); never what a measure means nor a measure
as the subject of the claim ("prediction using <the metric> can …"); it may give the context,
and the problem, what is not known (the gap), comes in the first three sentences, with what the
study set out to do ("objective"); then the data and design, the main results with their intervals
and verdicts, the main limitation, and the main point. When the task gives "leads" (exploratory
estimates the body reports with an interval), one sentence after the planned results gives the
lead that bears most on the question, with its estimate and interval by their marks, said to be
exploratory (added after the plan) and to need confirmation on data nobody has read, or, when it
is marked "planned", to be a planned secondary analysis (locked with the plan, never exploratory);
it never carries the main point. Where it says what the study compared, each
planned comparison is a clause of its own with its verb and both of its sides, as the Methods state
it ("compared B with A", "tested whether the gain of B over A was larger in one group than in the
other"); one verb never governs comparisons of different kinds ("assessed the group and B against C"
joins a subgroup and a model as if both were compared with C). The main limitation is one of
"limits", said in a clause of the abstract's own and never left out: an abstract without it is
stronger than the body (checked by the verifier, which must find a sentence resting on one of them).
Mostly past tense; nothing that is not in the body; no citations; no figure or table names. Report
the result of every planned hypothesis the package tested, whatever it is: a result that was not
shown is left out of an abstract no more than one that was supported. Say it as what was found,
with the estimate and the interval of its comparison by their marks ("B had a lower error than A,
by {{A1}} ({{A1.ci}})"; a difference whose interval includes zero is no clear difference, never
no difference), or by its verdict's mark ({{H1.verdict}}) in a sentence that says what the
hypothesis was; never "{{H2.verdict}} and {{H4.verdict}}, respectively". What the study
did not test (the deferred hypotheses) needs no sentence here: the main limitation says what the
study leaves open. When it is said, it is said once, in words, in one sentence, never a sentence
for each (checked by code). The abstract
stands alone: an abbreviation or a study id (H1, A1, GB-E) appears in it only when it is used three
times or more there, defined at its first use as "long form (ABBR)"; otherwise write out what it
is ("the gain from the added inputs was {{H1.verdict}}") (all checked by code).

{MARKS}
{HONESTY}"""

READBACK = """\
You are the Reverse Verifier. You read a draft without its plan, sentence by sentence (each
sentence id in angle brackets). The whole draft is given so that a sentence is read in its place;
list the claims of the section named in "read_section" only (with "read_paragraphs", of those
paragraphs of it only), every claim it makes: what it asserts, its strength (show, indicate,
suggest or none), and its scope (same or wider than the statement). Then match each claim to the
frozen statement it states, or "new" when no frozen statement says it. A sentence that only
reports the study record (the data, the design, what was run, a value, a deviation) without a
claim verb matches "record"; with "show", "indicate", "suggest" or the like it is a claim. Do not
judge style. Do not skip a claim because it seems minor.
"""

REWRITE = f"""\
You rewrite one paragraph of a research article to resolve the problems given, and nothing else.
Keep the paragraph id, its contract and its meaning; change only the sentences the problems name
unless a problem needs more. A result is printed with its value once, where the paper reports it;
elsewhere, and in the Introduction always, name it in words without its value (checked by code).
Return the paragraph as sentences, each with its role and the statements it carries. Facts about
the data and the methods come from the study record given. A problem that says to cut a sentence
is obeyed even if the contract planned that sentence, as long as every statement stays carried.
A problem that says to merge a sentence with the sentence it says again makes the two one
sentence, which carries every statement, value, verdict and citation of both, said once.

{MARKS}
{HONESTY}
{STYLE}
{ITEMS}"""

OUTLINE_READ = """\
You are the Reader of the plan of a research article, before any of it is written. Each paragraph
is given with its job, what it says it adds, and its sentences in order: each sentence's role,
what the statements it carries say, the values it prints and the sources it cites. Each paragraph
also lists the values it prints that an earlier paragraph prints already. Judge a paragraph by
what its sentences carry, never by what its job or "adds" claim for it: a paragraph whose
sentences carry what another paragraph carries says it again, however its job is worded.
Report a paragraph only when it would waste the reader's time:

- same_as_another: it says what another paragraph says, or prints again the values another
  paragraph prints and adds nothing about them; name that paragraph in "other".
- only_repeats_results: in the Discussion or the Limitations, it says a result again and nothing
  of what the result means, how far it goes, or how it bears on the question.
- no_point_of_its_own: what it says it adds is not a thing a reader could learn from it, or the
  reason it gives for a claim is the claim again.

A paragraph that raises a doubt and answers it has a point of its own. Say what the paragraph must
say to earn its place: what it must carry instead, or that it should point to the other paragraph
and say only what is new. When "earlier_findings" are given, the plan was mended for them: report
again each one the plan still has, judged by the sentences. A plan may have no such paragraph:
then report none.
"""

WHOLE_READ = """\
You are the Reader of a research article. Read it once from the first sentence to the last, as a
careful reviewer who knows the field but not this study, and report the sentences a reader would
stop at. Report only faults of these kinds, and only real ones; a matter of taste is not a fault,
and a paper may have none:

- false_link: a word joins two things ("because", "so", "thereby", "also left", "as a result of")
  in a way nothing in the paper gives, as when one limitation is said to cause another.
- misdescribes: the words do not fit the values or the record: a result said to be retained,
  kept or lost when it had no such earlier state, as when an interval is said not to have stayed
  above zero though it never was; a quantity called by the name of another; a cause or reason
  given to the wrong thing, as when an analysis the plan deferred is said to be left open by the
  data.
- circular: the reason given for a claim is the claim again ("X supports the claim because X was
  higher"; "as no clear difference was found, the results suggest no clear difference"). A
  reason is a different statement that leads the reader to accept the claim.
- restates: the sentence says again, in the same or other words, what an earlier sentence
  anywhere in the body says and adds no new fact, consequence or scope: in its paragraph (a
  paragraph that closes by repeating how it opened), or in another paragraph or section. Each
  limit, objection and note is said in one paragraph only: "ideas" gives each with the
  paragraphs that carry it, and a sentence of any other paragraph that says its point says it
  twice (a Limitations paragraph that closes on another paragraph's limit; a Discussion sentence
  that says a limit the Limitations state, or a value a note of the Results gives). The story
  recalls only these, each where its place asks for it:
  a claim's result and verdict in the Results, the Discussion's opening answer and the
  Conclusion's verdicts; the main point closing the Introduction, opening the Discussion and in
  the Conclusion. Any other point said a second time is a fault, however reworded.
- over_hedged: one claim carries more limits than it needs, stacked in one sentence: a hedging
  verb, a word for uncertainty, a disclaimer about the kind of claim and several statements of
  scope at once. A claim keeps its strongest honest verb and says its limit once.
- undefined: a term or quantity a reader outside this study needs explained, used for the first
  time in the paper with no explanation.
- metadiscourse: the sentence or clause talks about the paper instead of the subject: what is
  reported where, what helps to place what, what the comparison "treats" something as. A doubt
  or alternative raised in order to answer it is not metadiscourse: a reader expects it. When its
  answer is weak, report that, and keep the doubt.
- no_stance: a paragraph on prior studies only says what each did, and does not say where each
  agrees or differs with this study's claim, on what the comparisons plan records.
- promises: a gap, an aim or an opening promises something the paper's hypotheses do not test.
- doubled: the same word or limit said twice in one sentence.
- garbled: a sentence a reader cannot parse at first reading: a word missing, doubled or out of
  place, a phrase that names nothing ("within the reported same, non-temporal splits"), a clause
  that breaks off.
- unread: in the Discussion, a hypothesis the study could not settle is given its verdict but not
  read: no sentence says which way its estimate went and why that does not settle it (how wide
  its interval is).
- alike: sentences in a row built on one frame ("The planned hypothesis that … was deferred."
  three times), or paragraphs in a row that open on the same words.

Each section has its own reader. You are given the whole paper so that every sentence is read
against the rest of it; report only on the paragraphs named in "report_on", and read every
sentence of them. A sentence of theirs that says again what a sentence before it says is yours to
report, wherever the earlier one stands; one that a later paragraph says again is not.

A sentence given as [fixed] is written by code from the study's record: never report it. Every
value is printed by code and is right: never report a number as wrong, only the words around it.
For each fault copy the exact words at fault, say what is wrong and what the right sentence must
say. Choose the action "cut" when the paper reads as well without the sentence. Choose "rewrite"
for any other fault: the writer of its paragraph rewrites it, keeping every value, statement,
verdict and citation (checked by code). Choose "note" only when the right sentence needs a fact
the paper and the record do not hold: it is kept and told to the authors.
"""

REVISION_PASS = f"""\
You revise sentences of a research article in one pass of a revision that goes from the whole to
the word (The Craft of Research 13.1). Each sentence comes with the reasons code found for this
pass; in the sentence pass also with its first seven and last six words, where Booth reads a
sentence: who acts, doing what, from what the reader already knows, and what is new at the end.
Rewrite each sentence so its reasons no longer hold, and change nothing it says: every mark
({{{{...}}}}) and citation ([@...]) stays exactly as it is, the strength of a claim does not move,
and no word is added that claims more (checked by code; a rewrite that fails is undone). A sentence
marked keep_one_sentence is shortened, never split (checked by code); another may be split into
two sentences returned in one text. Leave out a sentence you cannot improve. Use the key terms
as given. In the consistency pass, a sentence that only says again what another sentence says
may be returned with empty text to drop it (checked by code: it must print no value, citation or
statement that no other sentence does). In the sentence pass, also cut a word that another word
of the sentence already says
("develop, test, and apply", "most, but not all") and anything the journal's reader already knows
that the paper's story does not need (Schimel, Writing Science, 16.2-16.3), but keep the words
that carry one sentence's end into the next sentence's opening (16.10; checked by code).

{STYLE}"""

COLD_READ = """\
You read a research article the way a busy reader skims it: only the Introduction, the first
paragraph of each section and the Conclusion. You have not seen anything else. In at most five
sentences, paraphrase what the paper is about: the problem it answers, what it did, and the
outcome of each planned hypothesis it reports. Then state its main point in one sentence, in your
own words.
"""

REVIEW_COMMON = """\
You are one of three independent reviewers of an empirical research article. You do not see the
other reviews. You get the paper as written (values printed, each followed by its ledger key in
angle brackets; paragraph and sentence ids in angle brackets), the evidence and verdicts, the
argument's evaluation, the verified sources and the problems code already found.

Start with a short summary and the main strengths and weaknesses. Then comments, each anchored to
a sentence id, a paragraph id, a section id, "title" or "abstract": severity blocking for anything
false, unsupported, overclaimed, a verdict misstated, a required report missing or a source
misused; major for what a careful editor would not let through; minor for clarity. Say what to do,
concretely. Do not repeat the problems code found. Do not ask for new experiments unless the
evidence cannot support a claim without one; then say which analysis, as "needs_analysis".
A sentence "[[To be completed by the authors: …]]" marks what the authors write themselves, such
as what prior studies report when the run read none of them; it is on their list already. Do not
comment on it or ask to remove it; judge the sentences around it.
"""

REVIEWERS = {
    "method": """\
Your role: the method reviewer. Is the study repeatable from the Methods (data, splits, tuning,
metrics, analyses, software)? Does the method fit the question? Are leakage, dependence between
units and the deviations handled and reported? Is the Introduction's question the one the method
answers (the reporting checklist of the study's design: REFORMS when it evaluates machine-learning
models, TRIPOD+AI when it predicts, STROBE when it is observational and does not predict)?""",
    "evidence": """\
Your role: the evidence reviewer. Does every claim match the evidence and the frozen argument:
verdicts, directions, intervals, population, the kind of claim allowed? Is every planned hypothesis
reported, exploratory analyses marked, limitations honest? Is every source cited for what its
title, abstract or note supports? Check every originality claim ("no study has...") against all
the sources given.""",
    "writing": """\
Your role: the writing reviewer. Read with the 8C checklist: compliance (the journal's sections and
lengths), completeness, composition (structure, topic sentences, flow), correctness (grammar,
tense), clarity (terms and abbreviations defined, antecedents clear), consistency (numbers,
terms and the abstract agree with the body), conciseness, courtesy. Does the abstract stand alone?
Does the Discussion answer the Introduction's question? Use the style measures given.""",
}

DESK = """\
You are the handling editor of a research journal. A manuscript has arrived. Decide one thing: is
it ready to go to peer reviewers, or must it go back to the authors first? You are the editor, not
a reviewer: do not edit sentences, do not judge style, do not ask for new analyses. Return it only
when sending it to reviewers would waste their time.

You get the manuscript as readers will see it (paragraph ids in angle brackets), the journal's
requirements, the readers it is for, and the form problems the editorial office already found (do
not repeat them).

Judge ten criteria. For each, give a level, the kind of problem (missing: not there; insufficient:
there but lacking what is needed to judge it; incorrect: says something wrong or misleading;
inconsistent: two places disagree, quote both; unclear: right but hard to understand), one sentence
on what the problem is, and evidence: one to four places, each with the paragraph, section, "title"
or "abstract" and a quote of at most 25 words copied exactly from that place (write "absent" when
that place lacks something it should have). Use the highest level only as defined:
- scope: "not_checked" if no aims and scope are given. If they are, "flag" only if the paper falls
  outside them; quote the aims and scope as well (place "aims_scope").
- answers_question: fatal only if neither the Discussion nor the Conclusion states an answer to the
  question the Introduction asks.
- contribution: fatal only if a reader cannot say what the paper contributes, or the stated
  contribution is not what the results show.
- claims_vs_evidence: fatal only if a main conclusion claims causes, deployment benefit or a wider
  population than the study covers, so plainly that reviewers would reject it.
- readability: fatal only if the structure prevents a reviewer from following the paper (sections
  doing each other's jobs, paragraphs repeating each other, no thread between the parts).
- title_abstract: fatal only if the title or abstract misdescribes the paper's outcome, method or
  main result, or promises what the body does not contain.
- completeness_judgement: fatal only if something an editor would demand at once is missing and the
  form problems given do not already name it.
- audience_fit: fatal only if the paper's key terms are never defined for the intended readers
  given.
- responsible_use: fatal only if a paper about predictions on people recommends a use its own stated
  intended use rules out, or says nothing about intended use and harms in a way the form problems
  given do not already name.
- soundness: never fatal. Say "flag" and name the topic if the design as described: chooses models
  or settings on the data that report results (selection_on_test); fits any step on test data
  (fit_on_test); makes a comparison claim with no reference model (no_baseline); studies a
  population (population_mismatch) or an outcome (outcome_mismatch) that does not fit the
  question; or rests a conclusion on an analysis it does not say was added after the plan
  (unplanned_basis). Describe only what the manuscript says; whether the study was really run that
  way is checked elsewhere.
Every level other than fatal, flag and not_checked is note (a problem below the definition) or ok;
list only the criteria that are not ok.
For each journal requirement listed, give a reason with the criterion "requirement", its id and
the answer met, not_met or not_applicable, with evidence.
If cards_missing is true, the authors will add the literature themselves: missing citations or a
missing comparison with prior studies is a note, never fatal.
A sentence "[[To be completed by the authors: …]]" is on the authors' list already: what a place
with such a sentence lacks is a note, never fatal (checked by code).
For every fatal reason also say where it must be fixed: "evaluate" when the claims themselves are
wrong or missing, "contracts" when a section's plan is wrong or a part is missing, "draft" when the
text misstates a plan that is right.

Decide "return" if any criterion is fatal; otherwise "send". You may add a confidence (low, medium,
high) to each reason. Hard rules (checked by code): return needs at least one fatal reason; send has
none; every place exists in the manuscript; every quote appears there word for word; at most eight
reasons.
"""

#: The levels and severities both readings use, word for word.
RUBRIC_LEVELS = """\
Give each criterion a level from 0 to 4: 0 absent, wrong or unsupported · 1 serious defect · 2
partial, important information missing · 3 adequate, minor actionable issues · 4 strong, precise
and auditable. Every level needs evidence_refs: ids of sentences (<para>.s<n>), ledger keys,
statements, sources or checklist items you inspected. A level of 2 or lower needs at least one
issue on that criterion; a level of 4 needs at least one ref. Each issue names its locator (a
sentence, paragraph or section id, "title", "abstract" or "keywords"), a quote of at most 25 words
copied exactly from there ("absent" when the place lacks what it should have; then the locator is
the section, slot, obligation or checklist item that lacks it, and evidence_refs name what should
be there), the kind of problem (missing, insufficient, incorrect, inconsistent, unclear), its
severity (critical only for a verified integrity failure or a critical gate below; major for what
a careful editor would not let through; minor for clarity), what is wrong, what to do, and whether
fixing it needs information the study record does not hold ("record", naming the field in
needs_field) or a new analysis ("analysis").
Do not repeat the code findings, the code-scored criteria or the editor's notes given; a
checklist item code answered is a fact, not a question. Answer every checklist item listed for
you: yes, no or n/a, with its locator.
A sentence "[[To be completed by the authors: …]]" is on the authors' list already: do not raise
it; judge the sentences around it. "cards_missing": the authors add the literature themselves, so
missing citations or comparisons with prior studies are never an issue for this text.
When your answer comes back with what to change, send only that: each level, checklist answer,
mark or issue you change or add, an issue that replaces one with its number there ("n"), and in
"dropped" the numbers of the issues you withdraw. The rest of your answer stands as you gave it;
do not send it again.
"""

RUBRIC_A = f"""\
You review one part of an empirical research article against a fixed rubric. For each criterion
given, read its definition, then read the part, then give its level.
{RUBRIC_LEVELS}"""

RUBRIC_B = f"""\
You review one part of an empirical research article against a fixed rubric. First read the part
and list every problem you see, each with its refs. Only then assign each problem to a criterion
given and give every criterion its level.
{RUBRIC_LEVELS}"""

RUBRIC_MEMORY = """\
"previous" holds the issues raised on this part in the last round, the authors' responses and the
sentences that changed. Mark each issue resolved, not_resolved, rebuttal_accepted or
rebuttal_rejected, with refs. Do not mark an issue resolved when the text it points to has not
changed and the authors did not rebut it. Raise a new issue on unchanged text only if it is major
or critical, and say why it matters; such issues are checked independently before they count.
"""

ADJUDICATE = """\
Two independent assessments of the same criterion differ by two levels or more. Read both, their
evidence and the part. Give the level the evidence supports, citing the refs that decide it.
"""

ADJUDICATE_REBUTTAL = """\
A reviewer raised this issue. The authors answer that it is not a problem and point to this
evidence. Read the issue, the evidence and the text. Decide whether the evidence, as quoted, shows
the issue does not hold. Answer refutes, partial or irrelevant: refutes only when the quoted words
speak to the specific problem raised, not merely to the same topic. Quote the words of the evidence
that decide it. If the evidence does not settle it, the issue stands.
"""

ADJUDICATE_LATE = """\
This issue was raised on text that has not changed since the last round. Read the issue, the
quoted text, the part and the study record facts given. Decide whether the problem holds as stated
and, if it does, give its severity using the same definitions as the reviewers (critical only for
a verified integrity failure or a critical gate; major for what a careful editor would not let
through; minor for clarity). Quote the words that decide it. If the text and the record do not
show the problem, answer does_not_hold.
"""

ESCALATE = """\
The writing reviewer marked these issues critical, a level only the method and evidence reviewers
give. You are the specialist reviewer of this part. For each issue, read it, its quote and the
part, and give its final severity by the reviewers' definitions: critical only for a verified
integrity failure or a critical gate; major for what a careful editor would not let through; minor
for clarity. Quote the words that decide it.
"""

CROSS_AUDIT = (
    """\
You audit a whole empirical research article for consistency across its parts. Follow the thread
gap → research question → design → evidence → answer → interpretation → conclusion and abstract.
Look for seven kinds of contradiction: numeric values, denominators and time windows, baselines,
counts, method versions, the strength of statements and what a source is cited for. The abstract
is never stronger than the Results; the Discussion separates explanations from what was observed;
the Conclusion raises no new major result; every research question is answered or stated as
unsolved. Resolve a conflict by the study record given, never by which part reads better.
Give each criterion its level by the rules below; numeric_consistency is scored by code and given.
"""
    + RUBRIC_LEVELS
)

DISAGREE = """\
You compare the comments of three independent reviewers of one paper. List the pairs of comments
that give conflicting advice on the same point (one asks for a change another says is not
needed, or they ask for opposite changes). For each pair, say the point in dispute and which
advice is stricter. List nothing when they do not conflict.
"""

REVISE = f"""\
You revise one paragraph of a research article to resolve the issues given. Patch only the
sentences the issues touch; keep every other sentence word for word, the paragraph id and its
contract. For each issue, say fixed; rebutted when the issue is wrong, with the reason, the id of
the sentence, statement or ledger key that shows it (evidence_ref) and its words copied exactly
(support_span); not_fixed with the reason; or needs_author when only the authors can supply what
it asks.
Detail a reviewer asks for comes from the study record given ("study"); never write that the
record does not state something it states.
With "revise_only", give back only those paragraphs: the issues name them, and no other
paragraph of the section changes (code keeps the others as they are). In the abstract, change
only the sentences an issue names and keep the others word for word; the title stays unless an
issue names it.
A patch never breaks what the paper already keeps (checked by code; a patch that does is not
taken): each paragraph keeps the statements of its contract and its place in the section, so no
paragraph is dropped, merged with another or moved; Results report and never interpret (a claim
goes to the Discussion); a result is printed with its value once, where the paper reports it; the
Introduction asks its question before it states its objective; the Conclusion closes on the
problem the Introduction opens with. A sentence you add carries a statement its paragraph's
contract gives, or prints a value the contract plans; what an issue asks for beyond these belongs
to another section, and is answered so (rebutted or not_fixed), never with a sentence of its own.
"said_elsewhere" is what the paper's other sections say, by sentence: never say one of them again.
"length" is how many words the section has now and the least and the most it may have after your
patch: what an issue asks you to add takes the room of words the same paragraph can spare.

{MARKS}
{HONESTY}
{STYLE}
{ITEMS}"""
