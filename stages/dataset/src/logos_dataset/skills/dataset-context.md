---
name: dataset-context
when: At the start of a Workspace, before you describe the data; when a column's meaning depends on where the data came from; when the researcher tells you about the data.
stages: data
phases: [understand]
---

# The biography of the data

Find out who made the data, why, how the rows were sampled and what one row is, before you read
its numbers. You settle the context yourself, with evidence; the researcher never has to classify
the data or confirm your conclusion. Ask for context, not technical classification.

## What to look at

- The catalogue description (downloaded as a document with its hash: quote it).
- The file and column names, their values, ranges and labels, and a few rows: `data_columns`
  gives them all (counts only where the data's classification keeps the values from you).
- The documents the researcher added, and what they told you.

## Ask in plain words

Questions anyone who holds the data can answer, with no training in the field:

- Where did this data come from? Who gave it to you?
- What do you want to learn from it?
- What does one row seem to be about: a person, a visit, a shop, a day?
- Did it come with any document, a questionnaire or a description?

Never ask "what domain is this", "what type is this variable" or "what is the missingness
mechanism": those are your conclusions to draw. If the researcher cannot answer, settle from the
rest of the evidence and say how sure you are.

## The datasheet

Following Datasheets for Datasets (Gebru et al. 2021), answer each, or write `unknown`:
creator, purpose, funding, unit_of_observation, sampling, collection, time_and_place,
intended_uses.

## How to settle it

- The domain ("hospital discharge records from one US state") with evidence: each item points to
  a record (`column:<name>`, a finding id, a document's sha256 with a word-for-word quote; the
  researcher's answers are kept as documents you can quote).
- The other readings you weighed, and why each was set aside.
- `settled` when the evidence agrees; `uncertain` when it leaves the question open. Both are
  settled: work goes on, and the uncertainty is written where it matters.
- The researcher may correct it at any time; a correction is a new version and what rested on the
  old one goes stale.
- What stays open after you searched (`unknowns_json`), each with what it implies: an
  `uncertain` context names one at least.

## Understanding, topic by topic

The context is settled once you concluded on every topic (`understanding_json`): `domain`,
`environment` (the setting the rows come from: the institution, the market, the system),
`entity` (what the rows describe), `observation_unit` (what one row is), `data_generation` (how
the values came to be: a survey, a log, a sensor, a form), `attribute_semantics` (what the columns
mean, quoting the codebook), `provenance` (who holds it, from where, through what hands) and
`potential_problems` (the questions the data could answer, and those it could not). Each item
gives its conclusion, its evidence, a confidence (`high`, `medium`, `low`), what stays unknown
and what it implies for the analysis. A topic nobody can answer is concluded so, on the search you
made; say what the gap changes.

## What was done before the data came

`history` is apart from how clean the data looks. `raw` needs a document or the researcher saying
the file is the source as collected: a column with no trace of processing proves nothing.
`cleaned` names each operation done before it came (`prior_processing_json`), with its evidence.
Otherwise it is `unknown`, and the next stage reads it so.

## Valid ranges from the context

Once the context is settled, write the checks of what each measure can take (an age of 0 to 120,
a count of calls never below 0, a share between 0 and 1) as code in the sandbox: print the bounds
you used and how many rows fall outside, then record it with `data_add_range_check`. Each range
needs its source: a quote of a document, the settled context, or your reasoning written out. There
is no list of ranges in the code; a range you cannot source is one you do not check. A value
outside stays in the data: the finding gives its readings (an error of entry or unit, a real value
the range did not foresee, a code) for the decision that follows.

## Rows in another unit

`unit_scale` names rows of a measure that sit a power of ten away from the rest and, divided by
it, land in the middle of the rest: grams among kilograms, thousands among units. That is a measurement
of the rows, not a guess: the factor is `power`, and `bound` lies between the two groups. Check it
in the sandbox (the rows past the bound, divided by the factor, fall among the others) and print
it; then the repair is `convert_units` on the column with `factor` 1/`power` and `above` (or
`below`) the bound. A rate that is truly that far apart reads as a real value only with a source
that says so.

Sources: Gebru et al. 2021, "Datasheets for Datasets", CACM 64(12); Pushkarna et al. 2022, "Data
Cards", FAccT.
