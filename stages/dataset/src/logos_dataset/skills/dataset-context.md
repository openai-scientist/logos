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

## What to ask

Read first, then ask only what is left and changes the work, as your own reading. Whoever holds
the data can say where it came from, what one row is, what they want to learn, and whether a
document came with it. The domain, the type of a variable and why values are missing are your
conclusions to draw. What nobody confirms stands as your assumption: say how sure you are.

## The datasheet

`datasheet` follows Datasheets for Datasets (Gebru et al. 2021): what the sources do not answer is
left out and stands as `unknown`.

## How to settle it

- The domain ("hospital discharge records from one US state") with evidence: each item points to
  a record (`column:<name>`, a finding id, a document's sha256 with a word-for-word quote; the
  researcher's answers are kept as documents you can quote).
- The other readings you weighed, and why each was set aside.
- `settled` when the evidence agrees; `uncertain` when it leaves the question open. Both are
  settled: work goes on, and the uncertainty is written where it matters.
- The researcher may correct it at any time; a correction is a new version and what rested on the
  old one goes stale.
- What stays open after you searched (`unknowns`), each with what it implies.

## Understanding, topic by topic

What the later stages read (`understanding`): `domain`, `environment` (the setting the rows come
from: the institution, the market, the system), `entity` (what the rows describe), `observation_unit` (what one row is), `data_generation` (how
the values came to be: a survey, a log, a sensor, a form), `attribute_semantics` (what the columns
mean, quoting the codebook), `provenance` (who holds it, from where, through what hands) and
`potential_problems` (the questions the data could answer, and those it could not). Each item
gives its conclusion, its evidence, a confidence (`high`, `medium`, `low`), what stays unknown
and what it implies for the analysis. A topic nobody can answer is concluded so, on the search you
made; say what the gap changes.

## What was done before the data came

`history` is apart from how clean the data looks. `raw` needs a document or the researcher saying
the file is the source as collected: a column with no trace of processing proves nothing.
`cleaned` rests on such words, or on the operations done before it came (`prior_processing`).
Otherwise it is `unknown`, and the next stage reads it so.

## Valid ranges from the context

Once the context is settled, write the checks of what each measure can take (an age of 0 to 120,
a count of calls never below 0, a share between 0 and 1) with `data_add_findings`: give the bounds
and code counts what falls outside, also in the columns a step made. Each range
needs its source: a quote of a document, the settled context, or your reasoning written out. There
is no list of ranges in the code; a range you cannot source is one you do not check. A value
outside stays in the data: the finding gives its readings (an error of entry or unit, a real value
the range did not foresee, a code) for the decision that follows.

## Rows in another unit

A `unit_scale` finding is a measurement, not a guess: each value was read beside the column's usual
one, or beside that of the rows alike on `like`. `power` is the factor, and `bound` parts the two
groups best: past it lie all of them but `n_missed`, with `n_taken` that are not. The repair is
`convert_units` on the column with `factor` 1/`power` and `above` (or `below`) the bound; where many
are missed, one bound cannot repair the column, and that is said. It changes what those cells mean,
so the person decides, on the card of the step: propose it, its reason showing a few of the rows
beside ordinary ones and the average as it is and once converted. Few people hold a receipt: the
measurement, with their word where they gave one, is a reason to convert, written as just that.
Where they refuse, the values stay, the finding is `kept`, and the plan shows the answer both ways.

Sources: Gebru et al. 2021, "Datasheets for Datasets", CACM 64(12); Pushkarna et al. 2022, "Data
Cards", FAccT.
