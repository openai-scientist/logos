# dataset

Engine `dataset`. It reads an uploaded table (`platform.dataset/v1` input) and writes a data card.

## Steps

| Step | Does | Writes |
|---|---|---|
| `ingest` | reads csv, tsv, xlsx, sav, zsav, dta, parquet or zip; finds a codebook in a zip | `table.parquet`, `ingest.json` |
| `profile` | profiles every column with code; builds the card and the split | `profile.json`, `data_card.json`, `data_card.md` |
| `explore` | experimental, off by default (see below) | `explore.json`, `explore.md` |

## Published artifacts

- `data_card.json` (`dataset.data_card/v1`, primary): variables with type, label, measure, role, values
  with counts, user-missing codes, summary, flags; source file facts; access record; gaps; split.
- `data_card.md` (`dataset.data_card_markdown/v1`): the same as a Variable View table.

`n_valid` counts all non-missing cells; for a numeric column with text codes the statistics use the
numeric part only. Values are listed most frequent first.

## Explore (experimental, off by default)

`explore` lets a Data Formulator analyst work on the exploration rows. It is off by default because
Data Formulator shows sample rows to its model and its local sandbox (an audit hook) is not a security
boundary. Production needs DF's docker sandbox (not built). The published `explore.md` holds the executed
code, the analyst's summaries and the names and shapes of derived tables; no output text and no table row.

## Values on the card

A variable lists values only when it has at most `max_levels` distinct valid values. Levels with fewer
than `min_cell` rows are merged into one entry (`<k levels below min_cell>`), and their SPSS value labels
are dropped. A near-unique text column is `free_text` and lists nothing. Min and max of scale variables
are single values of one row each (a card caveat says so).

## Settings (`DatasetSettings`)

`min_cell` 5, `high_missing` 0.5, `max_levels` 30, `text_codes_max` 5, `numeric_share` 0.98,
`ordinal_max_levels` 11, `exploration_fraction` 0.3, `retry_base_delay` 2.0, `explore` false,
`max_unpacked_bytes` 1 500 000 000 (largest data file read from a zip).
