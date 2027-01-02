---
name: cleaning-decisions
when: When a finding is classified an error and needs a step, before proposing any cleaning step, or when choosing between dropping, flagging and filling values.
stages: data
phases: [treat]
---

# Choosing a cleaning step

A cleaning step answers what was found in the data. What stays unknown goes into the multiverse
(`data_multiverse`) and the limitations.

## Sourced or measured: both are evidence

An error is settled by a source (a document quoted word for word, the researcher's answer) or by
a measurement (a run of yours or a check, on this data version, without the outcome, that names
the rows and counts them). Either may lead to a step. Say which it is in the reason:
"measured: ..." or "sourced: ...", and the other reading where one is reasonable: it goes into the
multiverse and the limitations.

- Measured is enough when the data show the defect itself: rows equal on every column including
  a reference that is otherwise unique; a group of values exactly a factor (x1000, x100) away
  from the rest, which the factor brings back among them; dates written two ways in one column.
- A source is needed for what the data cannot show: what a code means (999, 0, -1), whether two
  rows are one case when no column identifies a case, when a value was written down, why cells
  are missing. With none, say what you assume, on the card of the step that rests on it.

## Prefer the step that keeps information

- A code that stands for missing (999, -1, "unknown"): one `to_missing` step, with `values` [999]
  and what the source says it `means`. It empties the cell and writes the flag
  `<column>__<means>` beside it, so nothing is lost. Several columns with the same code and
  meaning go in one step. Kept as it is, 999 is read as 999 days by every analysis: keep it only
  when the source shows it is a real value, the measurement favours no reading, or they refuse the
  step. When the document's meaning and the data disagree, it
  means `unknown` and the disagreement goes into the limitations.
- Spellings of one category ("Male", "male ", "M"): one `map_values` step with the mapping
  written out. `normalize_text` with `lower` when every level of the column is only case and
  spaces apart.
- A number stored as text: `cast`, with `decimal` where thousands may be grouped: 1,879 is one
  thousand with `.`, a little under two with `,`; 1.879 the other way round. A cell that is no number refuses the step:
  where a word ("?", "n/a") made the column text, `to_missing` with the words, then `cast`, both
  in one call of `data_propose` for all such columns.
- Dates written several ways: one `parse_date` step with every format the column uses; each cell
  becomes one day, `YYYY-MM-DD`. A cell two formats read as different days refuses the step:
  declare only the order the document or the other cells settle.
- Mixed units in one column: `convert_units` with the factor and the evidence for which rows are
  in which unit. Kilograms and pounds in one column overlap, so no
  bound parts them: look for the column that says which row is in which unit, or for two heaps a
  factor of 2.2 apart, and convert those rows with a code step. The outcome too, on it alone.
- Exact duplicate rows: `drop_duplicates` when the documents or the unit say one row is one case,
  or when the rows are equal on every column including a reference that is otherwise unique
  (measured). A value held by the copies and by no other row (`n_only_in_copies`) is such a
  reference: two cases agree on it by chance only rarely. Repeated units (one patient, many
  visits) are structure, not duplicates.
- A value outside what is possible (an age of 200, a negative count): weigh its readings (an error
  of entry, another unit, a code, a real value the range did not foresee) and take the step the
  evidence supports. The outcome too, in a step on it alone, before any average, and by the bound
  that says what is impossible (`above`, `below`), not by the values you saw: the rows kept aside
  may hold others. When another
  column tells which of its values are wrong, `to_missing` takes that in `where`. A value that is
  only rare is not an error: keep it, and say so.

## Steps that learn from the data

`fill_mean`, `standardize`, `frequency_encode`, and any filling, scaling or encoding computed
from the rows, learn from the data. Computed on the whole table they carry the confirmation rows
into the analysis. They belong to the analysis, fitted inside each fold of the next stage: state
them as such, do not apply them to the clean version. A step you write as code is tested for
this: if a row's result, or whether it stays, depends on the other rows, it is handed on to the
folds. Leaving out copies is the exception; one row for each value of several columns together is
`drop_duplicates` on those columns, not code.

## The recipe

- Weigh the options first: `data_findings` with the ids you are about to decide measures keeping
  each and the catalogue's treatment. Where a document or the data settle it, take that option and
  tell; ask one question for all of them only where two options are both reasonable and lead to
  different answers.
- Write the whole recipe in one call (`data_propose`), each step with the findings it answers (all
  of one column's that the same code explains). A step the researcher rejects stays as a branch:
  the multiverse weighs it against the one approved.
- Dropping rows changes the population: say who is dropped and what the result then describes.

Sources: Van den Broeck et al. 2005, "Data cleaning: detecting, diagnosing, and editing data
abnormalities", PLoS Medicine 2(10); Kuhn and Johnson 2019, Feature Engineering and Selection,
ch. 8; Steegen et al. 2016, "Increasing transparency through a multiverse analysis",
Perspectives on Psychological Science 11(5).
