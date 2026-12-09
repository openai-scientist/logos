"""The handoff on the Bank, Concrete and Wine tables as their authors publish them, sealed as the
profile recommends: on Bank, ``duration`` is asked about and, answered as known after the call,
handed on as a forbidden predictor beside "do not shuffle"; Concrete is split by its repeated mix;
Wine stays exploratory. Every document is valid against the schema, and the picture story of Bank
(the work of the eda job) takes under a minute.

Skipped without the files (see ``test_eda_real``)."""

import time

import pytest

from logos_data.objects import DatasetVersion
from logos_dataset import eda, handoff
from logos_dataset.cleaning import Cleaning
from logos_dataset.profile import profile
from tests.test_eda_real import _sealed

pytestmark = pytest.mark.slow


def _cleaning(name):
    checked, gate, _ = _sealed(name)
    version = next(iter(gate.record.items(DatasetVersion)))
    return checked, Cleaning(gate.record, version)


def _kinds(document):
    return {c["kind"]: c for c in document["constraints"]}


def test_bank_hands_on_duration_as_forbidden_and_no_shuffling():
    _, cleaning = _cleaning("bank")
    asked = [q["column"] for q in handoff.timing_questions(cleaning)]
    assert "duration" in asked
    handoff.answer_timing(
        cleaning,
        "duration",
        False,
        "the codebook: the duration is not known before a call is performed",
        "ana",
    )
    document = handoff.handoff(cleaning)
    assert handoff.schema_errors(document) == []
    kinds = _kinds(document)
    assert kinds["forbidden_column"]["columns"] == ["duration"]
    assert kinds["keep_row_order"]["binding"] is True
    assert kinds["positive_class"]["value"] == "yes"


def test_concrete_is_split_by_its_repeated_mix():
    _, cleaning = _cleaning("concrete")
    document = handoff.handoff(cleaning)
    assert handoff.schema_errors(document) == []
    group = _kinds(document)["split_by_group"]
    assert len(group["columns"]) == 7 and all("component" in c for c in group["columns"])


def test_wine_stays_exploratory():
    _, cleaning = _cleaning("wine")
    document = handoff.handoff(cleaning)
    assert handoff.schema_errors(document) == []
    assert "exploratory_only" in _kinds(document)
    confirmation = next(x for x in document["readiness"]["levels"] if x["level"] == "confirmation")
    assert confirmation["reached"] is False


def test_the_story_of_bank_takes_under_a_minute():
    _, cleaning = _cleaning("bank")
    started = time.perf_counter()
    fresh = Cleaning(cleaning.record, cleaning.version)
    told = eda.story(profile(fresh.ingested, fresh.outcome, fresh.p), fresh.findings())
    elapsed = time.perf_counter() - started
    assert 8 <= len(told.charts) <= 12
    assert elapsed < 60, elapsed
