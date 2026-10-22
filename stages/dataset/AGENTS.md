# Dataset engine

## Scope

Read the researcher's uploaded table, publish an SPSS-style data card (`dataset.data_card/v1`) with a
readable `data_card.md`, and publish a research brief (`dataset.brief/v1`, primary) that ties the
objective to one question. Code computes every number. A model sees the data card only, never a data
row. No data row is ever copied into a published artifact.

## Commands

Run from the repository root `logos/`:

- Service: `DATASET_SERVICE_KEY=<secret> uv run dataset-api`
- Tests: `uv run --package logos-dataset pytest stages/dataset/tests -q -n 4`
- Style: `uv run ruff check stages/dataset` and `uv run ruff format --check stages/dataset`
- Import rules: `uv run lint-imports`

## Layout

- `engine.py`: the `EngineSpec` (`ingest -> profile -> describe -> explore -> propose -> brief`, two
  light gates). Read it first.
- `steps/ingest.py`: read the file (`reading.py`, `codebook.py`), write `table.parquet`, `ingest.json`.
- `steps/profile.py`: profile columns (`profiling.py`), build the card (`card.py`), write
  `profile.json`, `data_card.json`, `data_card.md`.
- `steps/describe.py`: the model fills labels, concepts, ordinal order, roles; applies researcher edits
  (`researcher_fields` of a variable lists what a model may not change). `steps/propose.py`: questions,
  `concerns`, `n_complete`, order by code. `steps/brief.py`: objective, `brief.json`, `brief.md`, and the
  data card again (the brief names the SHA-256 of these exact bytes).
- `steps/explore.py`: experimental, off by default (`explore` setting). A Data Formulator analyst explores
  the exploration rows. The report keeps the executed code, the analyst's summaries and the name and
  shape of derived tables; no output text and no table row. It is off because Data Formulator shows
  sample rows to its model and its local sandbox (an audit hook) is not a security boundary;
  production needs DF's docker sandbox (not built). A failure in its set-up is a gap, never a failed run.
- `gates.py`: `data_card_review` and `question_choice`. `ask.py`: the `submit` name, schema helpers and the repair-text helpers of `run_call` (`logos_engine`).
- `prompts/*.yaml` and `rules.py`: each hard rule in a prompt has a check in code (`tests/unit/test_prompt_rules.py`).
- `settings.py`: `DatasetSettings`, edited by an admin on the Platform.
- `jsonsafe.py`: `to_jsonable` removes NaN/inf; every written JSON goes through it.
- `client.py`: the client factory; the client is the shared `logos_engine.OpenAIClient` (retries, pause on a provider outage via `ProviderUnavailable`, which describe and propose let propagate).
- `df_client.py`: `StageChatClient` (DF's calls pass `record=False`: DF sees sample rows) and `BudgetedClient` (`explore_max_tokens`; a provider outage, like a budget stop, propagates from explore so the run pauses).
- `tests/replay/`: hand-written provider replies for describe and propose; a changed tool schema fails them.

Rules: a variable lists values only when it has at most `max_levels` distinct valid values; levels
below `min_cell` are merged into one entry without text; a near-unique text column is `free_text`;
all cells are read as text for CSV/TSV/XLSX; a count below `min_cell` is `None`; every
attribute says where it came from (`*_source`); the exploration split is `exploration_mask` in `card.py`.
