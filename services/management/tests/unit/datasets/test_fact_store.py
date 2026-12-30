"""The core's table checks kept in ``table_checks``: one key per table, version, params and view,
findings given back as they were, and never a blocked event loop."""

import asyncio

from logos_data.objects import Finding

from management.datasets import fact_store


def _key(outcome=None, roles=()):
    return ("a" * 64, "datasetversion-1", "1.1", '{"min_cell":5}', outcome, roles, (), ())


def test_the_key_keeps_the_table_and_version_and_hashes_what_the_view_reads():
    plain = fact_store.row_key("table_checks", _key())
    assert plain["table_sha256"] == "a" * 64
    assert plain["check"] == "core:table_checks" and plain["checker_version"] == "1.1"
    # another outcome or another role is another fact
    assert (
        fact_store.row_key("table_checks", _key(outcome="churn"))["role_hash"] != plain["role_hash"]
    )
    with_roles = fact_store.row_key("table_checks", _key(roles=(("id", "unit"),)))
    assert with_roles["role_hash"] != plain["role_hash"]
    assert with_roles["params_hash"] == plain["params_hash"]


def test_findings_come_back_as_they_were_kept():
    finding = Finding(
        check="exact_duplicates", check_version="1", kind="exact_duplicates", columns=["a"],
        counts={"n_duplicates": 3}, based_on=["datasetversion-1"],
    )  # fmt: skip
    kept = fact_store._dump("table_checks", [finding])
    assert fact_store._restore("table_checks", kept) == [finding]
    assert fact_store._restore("table_checks", None) is None


def test_on_the_event_loop_thread_the_store_answers_nothing_rather_than_block():
    async def main():
        store = fact_store.TableCheckFacts(asyncio.get_running_loop(), session_factory=None)
        assert store.load("table_checks", _key()) is None

    asyncio.run(main())
