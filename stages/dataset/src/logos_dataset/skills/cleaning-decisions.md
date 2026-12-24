---
name: cleaning-decisions
when: When a finding is classified an error and needs a step, before proposing any cleaning step, or when choosing between dropping, flagging and filling values.
stages: data
phases: [treat]
---

# Choosing a cleaning step

A cleaning step answers a finding classified as an error. A signal or an unknown gets no step:
it is kept, and the unknown goes into the multiverse (`data_multiverse`) and the limitations.

## Sourced or measured: both are evidence

An error is settled by a source (a document quoted word for word, the researcher's answer) or by
a measurement (a run of yours or a check, on this data version, without the outcome, that names
the rows and counts them). Either may lead to a step; a step that drops rows or rests on an assumption waits for the researcher, the others are yours: do them and tell.
Say which it is in the reason: "measured: ..." or "sourced: ...". With a measured error, the
proposal's alternative is the other reading, and it goes into the multiverse and the limitations.

- Measured is enough when the data show the defect itself: rows equal on every column including
  a reference that is otherwise unique; a group of values exactly a factor (x1000, x100) away
  from the rest, which the factor brings back among them; dates written two ways in one column.
- A source is needed for what the data cannot show: what a code means (999, 0, -1), whether two
  rows are one case when no column identifies a case, when a value was written down, why cells
  are missing. There, ask when the answer could change the result; else say what you assume.
- A question recommends the option the evidence supports, not the most cautious one. "Unclear,
  keep it" is recommended only when the evidence is truly split.

## Prefer the step that keeps information

- A code that stands for missing (999, -1, "unknown"): one `to_missing` step,
  `{"values": [999], "reason": "not_applicable"}`. It empties the cell and writes the flag
  `<column>__<reason>` beside it, so nothing is lost: no `flag_value` before or after it. The
  reason is what the source says the code means (`not_applicable`, `no_answer`, `not_measured`,
  `invalid`, `unknown`). Several columns with the same code and reason go in one step. Never
  treat the code as a number: in a column of numbers, `data_keep_as_is` leaves 999 to be read as
  999 days by every analysis. Propose `to_missing` (its flag keeps which rows held the code);
  keep it as it is when the source shows it is a real value. When the document's meaning and the
  data disagree, the reason is `unknown` and the disagreement goes into the limitations.
- Spellings of one category ("Male", "male ", "M"): one `map_values` step with the mapping
  written out, `{"mapping": {"Male": "male", "M": "male"}}`. `normalize_text` with
  `{"case": "lower"}` when every level of the column is only case and spaces apart.
- A number stored as text: `cast`; cells that do not convert stay in the exception log, they are
  not made empty silently.
- Dates written several ways: one `parse_date` step with every format the column uses,
  `{"formats": ["%Y-%m-%d", "%d/%m/%Y"]}`; each cell becomes one day, `YYYY-MM-DD`. A cell two
  formats read as different days refuses the step: declare only the order the document or the
  other cells settle. Never a code step for dates.
- Mixed units in one column: `convert_units` with the factor and the evidence for which rows
  are in which unit; `above` or `below` limits it to the numbers beyond a fixed bound, such as
  `{"factor": 0.001, "above": 1000}` for grams among kilograms. The outcome too, on it alone;
  the researcher approves it.
- Exact duplicate rows: `drop_duplicates` when the documents or the unit say one row is one
  case, or when the rows are equal on every column including a reference that is otherwise
  unique (measured). A value held by the copies and by no other row (`n_only_in_copies`) is such
  a reference: two cases agree on it by chance only rarely. Repeated units (one patient, many
  visits) are structure, not duplicates.
- A value outside what is possible (an age of 200, a negative count): an error; set it missing.
  The outcome too: one `to_missing` step on it alone, with the codes or a bound from what it can
  be (`{"below": 0, "reason": "invalid"}`), before any average; the researcher approves it.
  A value that is only rare is not an error: keep it, and say so.
- `clip` at a fixed bound from the domain or the documents, never at a percentile of the data.

## Steps that learn from the data

`fill_mean`, `standardize`, `frequency_encode`, and any filling, scaling or encoding computed
from the rows, learn from the data. Computed on the whole table they carry the confirmation rows
into the analysis. They belong to the analysis, fitted inside each fold of the next stage: state
them as such, do not apply them to the clean version. A step you write as code
(`data_propose_code_step`) is tested for this: if a row's result depends on the other rows, it is
refused from the clean version.

## Each proposal

- Weigh the options first (`data_treatment_options`: keeping it, and the catalogue's treatment,
  each measured; list every finding you are about to decide in the same call), and put them to
  the researcher as one question with your recommendation.
- Say which findings it answers (all of one column's that the same code explains), what it
  changes (the proposal answers with its cells, rows and id; `data_preview_step` adds the findings
  it takes away), and one other reasonable step and why not that one. A step the
  researcher rejects stays as a branch: the multiverse weighs it against the one approved.
- Apply it with `data_approve_step`: it asks the researcher on a card when the step is theirs to
  decide, and runs at once when the evidence settles it.
- Dropping rows changes the population: say who is dropped and what the result then describes.

Sources: Van den Broeck et al. 2005, "Data cleaning: detecting, diagnosing, and editing data
abnormalities", PLoS Medicine 2(10); Kuhn and Johnson 2019, Feature Engineering and Selection,
ch. 8; Steegen et al. 2016, "Increasing transparency through a multiverse analysis",
Perspectives on Psychological Science 11(5).
