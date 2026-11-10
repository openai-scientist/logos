import copy
import gzip
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import pytest
from pydantic import ValidationError

from logos_eval.dataset_bench import real_tables
from logos_eval.dataset_bench.real_tables import (
    MANIFEST,
    Answer,
    Manifest,
    fetch,
    load_answers,
    load_manifest,
    read_header,
    sha256_of,
)
from logos_eval.so_survey import SOURCES


def _raw() -> dict:
    raw = json.loads(MANIFEST.read_text(encoding="utf-8"))
    raw["schema_"] = raw.pop("schema")
    return raw


def test_the_manifest_has_two_sets_of_one_table_per_domain():
    manifest = load_manifest()
    assert set(manifest.sets) == {"A", "B"}
    for tables in manifest.sets.values():
        assert sorted(table.domain for table in tables) == ["AI", "ML", "SE"]


def test_the_manifest_uses_no_survey_year_the_repository_already_ran_on():
    urls = [table.url for tables in load_manifest().sets.values() for table in tables]
    survey_urls = [url for url in urls if "StackExchange/Survey" in url]
    assert len(survey_urls) == 2
    for url in survey_urls:
        assert not any(f"/archive/{year}/" in url for year in SOURCES)


def _answer_fields_in(node: object) -> set[str]:
    fields = set(Answer.model_fields) - {"column"}
    if isinstance(node, dict):
        found = fields & set(node)
        for value in node.values():
            found |= _answer_fields_in(value)
        return found
    if isinstance(node, list):
        return set().union(*(_answer_fields_in(item) for item in node)) if node else set()
    return set()


def test_the_manifest_in_the_repository_holds_no_answer_field():
    raw = _raw()
    assert _answer_fields_in(raw) == set()
    planted = copy.deepcopy(raw)
    planted["sets"]["A"][0]["columns"][0] = {"column": "Age", "meaning": "planted", "tier": None}
    assert _answer_fields_in(planted) == {"meaning", "tier"}
    with pytest.raises(ValidationError):
        Manifest.model_validate(planted)


def _reused_survey_year(raw: dict) -> None:
    raw["sets"]["A"][0]["url"] = raw["sets"]["A"][0]["url"].replace("/2024/", "/2025/")


def _second_table_of_one_domain(raw: dict) -> None:
    raw["sets"]["A"][1]["domain"] = "SE"


def _closed_licence(raw: dict) -> None:
    raw["sets"]["B"][2]["licence"]["spdx"] = "CC-BY-NC-4.0"


def _table_in_both_sets(raw: dict) -> None:
    raw["sets"]["B"][0] = copy.deepcopy(raw["sets"]["A"][0])


@pytest.mark.parametrize(
    "corrupt",
    [
        _reused_survey_year,
        _second_table_of_one_domain,
        _closed_licence,
        _table_in_both_sets,
    ],
)
def test_a_manifest_that_breaks_a_rule_is_rejected(corrupt):
    raw = _raw()
    Manifest.model_validate(copy.deepcopy(raw))
    corrupt(raw)
    with pytest.raises(ValidationError):
        Manifest.model_validate(raw)


def _blank(column: str) -> dict:
    fields = dict.fromkeys(Answer.model_fields)
    return {**fields, "column": column}


def _fake_answers(tmp_path: Path, corrupt=None) -> Path:
    manifest = load_manifest()
    tables = {}
    for members in manifest.sets.values():
        for table in members:
            rows = [_blank(column) for column in table.columns]
            rows[0].update(
                meaning="A meaning invented for this test.",
                source=table.documents[0].id,
                locator="invented locator",
            )
            tables[table.key] = rows
    if corrupt is not None:
        corrupt(tables)
    path = tmp_path / "invented_answers.json"
    path.write_text(json.dumps({"schema": "invented", "tables": tables}), encoding="utf-8")
    return path


def test_the_answers_path_has_no_default():
    with pytest.raises(TypeError):
        load_answers()  # type: ignore[call-arg]


def test_answers_covering_every_column_are_accepted(tmp_path):
    manifest = load_manifest()
    answers = load_answers(_fake_answers(tmp_path), manifest)
    table = manifest.sets["A"][0]
    assert [row.column for row in answers[table.key]] == table.columns
    assert answers[table.key][0].meaning == "A meaning invented for this test."


def _first(tables: dict) -> dict:
    return next(iter(tables.values()))[0]


def _tier_without_a_sentence(tables: dict) -> None:
    _first(tables)["tier"] = "before_outcome"


def _answer_without_a_document(tables: dict) -> None:
    _first(tables)["source"] = None


def _answer_citing_an_unknown_document(tables: dict) -> None:
    _first(tables)["source"] = "a page nobody saved"


def _column_without_an_answer(tables: dict) -> None:
    next(iter(tables.values())).pop()


def _table_without_answers(tables: dict) -> None:
    tables.pop(next(iter(tables)))


@pytest.mark.parametrize(
    "corrupt",
    [
        _tier_without_a_sentence,
        _answer_without_a_document,
        _answer_citing_an_unknown_document,
        _column_without_an_answer,
        _table_without_answers,
    ],
)
def test_answers_that_break_a_rule_are_rejected(tmp_path, corrupt):
    path = _fake_answers(tmp_path, corrupt)
    with pytest.raises(ValueError):
        load_answers(path, load_manifest())


class _Stream:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self) -> "_Stream":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def iter_raw(self):
        yield self.body


def _table(body: bytes, member: str | None = None):
    table = load_manifest().sets["A"][0].model_copy(deep=True)
    table.path = "set/table.csv"
    table.archive_member = member
    table.sha256 = hashlib.sha256(body).hexdigest()
    return table


def test_fetch_unpacks_a_compressed_capture_and_pins_the_plain_file(tmp_path, monkeypatch):
    body = b"a,b\n1,2\n"
    stream = _Stream(gzip.compress(body))
    monkeypatch.setattr(real_tables.httpx, "stream", lambda *a, **k: stream)
    path = fetch(_table(body), tmp_path)
    assert path.read_bytes() == body
    assert not list(tmp_path.rglob("*.part"))


def test_fetch_takes_one_member_out_of_an_archive(tmp_path, monkeypatch):
    body = b"q1,q2\nx,y\n"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("responses.csv", body)
        archive.writestr("other.csv", b"not this one")
    stream = _Stream(buffer.getvalue())
    monkeypatch.setattr(real_tables.httpx, "stream", lambda *a, **k: stream)
    path = fetch(_table(body, "responses.csv"), tmp_path)
    assert path.read_bytes() == body
    assert [p.name for p in tmp_path.rglob("*") if p.is_file()] == ["table.csv"]


def test_fetch_rejects_a_file_with_the_wrong_hash(tmp_path):
    table = _table(b"the pinned bytes")
    target = tmp_path / table.path
    target.parent.mkdir(parents=True)
    target.write_bytes(b"other bytes")
    with pytest.raises(ValueError, match=table.sha256):
        fetch(table, tmp_path)


def test_read_header_stops_before_the_data_rows(tmp_path):
    path = tmp_path / "table.csv"
    path.write_text("a,b\nquestion a,question b\nsecret,row\n", encoding="utf-8")
    assert read_header(path) == [["a", "b"]]
    assert read_header(path, 2) == [["a", "b"], ["question a", "question b"]]


def _holdout() -> Path:
    return Path(os.environ["LOGOS_DATASET_HOLDOUT"])


@pytest.mark.live
@pytest.mark.skipif(
    "LOGOS_DATASET_HOLDOUT" not in os.environ, reason="LOGOS_DATASET_HOLDOUT is not set"
)
def test_the_local_files_match_the_manifest_by_hash_and_header():
    for tables in load_manifest().sets.values():
        for table in tables:
            path = fetch(table, _holdout())
            header = read_header(path, table.header_rows)[0]
            assert header == table.columns, table.key
            for document in table.documents:
                assert sha256_of(_holdout() / document.path) == document.sha256, document.path
