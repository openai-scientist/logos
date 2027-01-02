"""The Evidence Registry of a Dataset Workspace, built by code from the core's objects."""

from logos_data.objects import (
    ColumnMeaning,
    DatasetVersion,
    Evidence,
    Finding,
    NumberWarning,
    Run,
)
from logos_data.record import MemoryRecord
from logos_data.statements import Statement, standing
from logos_question.data_view import stated

from management.workspace.data.evidence import objects, registry
from management.workspace.statements import _summary


def _version(raw: str) -> DatasetVersion:
    return DatasetVersion(
        raw_sha256=raw, source="s", reader="csv", tier1_sha256=f"t-{raw}",
        environment={}, rows=10, columns=3,
    )  # fmt: skip


def _finding(version: DatasetVersion, check: str, **more) -> Finding:
    more.setdefault("based_on", [version.id])
    return Finding(check=check, check_version="1", kind="missing", columns=["age"],
                   counts={"missing": 2}, **more)  # fmt: skip


def test_each_claim_says_its_type_its_check_and_whether_it_rests_on_old_data():
    r = MemoryRecord()
    old, new = _version("a"), _version("b")
    r.append(old)
    r.append(_finding(old, "missing_values"))
    r.append(new)
    library = r.append(_finding(new, "missing_values"))
    proof = r.append(Evidence(code="df.age.isna().sum()", result={"n": 2}, author="agent"))
    r.append(_finding(new, "own_check", source="agent", statistics={"mean": 1.5},
                      based_on=[new.id, proof.id]))  # fmt: skip
    r.append(_finding(new, "bare_claim", source="agent"))
    r.append(ColumnMeaning(column="age", meaning="age, years", role="measure", proposed_by="agent",
                           based_on=[new.id]))  # fmt: skip
    r.append(ColumnMeaning(column="sex", meaning="paid by card", role="measure", quote="the",
                           document="d", sourced=True, proposed_by="agent",
                           based_on=[new.id]))  # fmt: skip
    run = r.append(Run(command="python a.py", tables={"t.parquet": "abc"}, image="img",
                       execution_status="succeeded", output_status="shown",
                       output={"mean": 1.5}, output_sha256="o", sequence=0,
                       based_on=[new.id]))  # fmt: skip
    r.append(NumberWarning(about=library.id, numbers=["7"], based_on=[library.id]))
    r.append(Finding(check="little_mcar", check_version="1", kind="skipped", columns=["age"],
                     reason="too few rows", based_on=[new.id]))  # fmt: skip

    made = objects(r)
    assert made["current_version"] == new.id
    by = {(e.source.get("check"), e.stale): e for e in made["entries"] if e.source.get("check")}
    assert by[("missing_values", True)].verification == "verified"  # on the old data: stale
    fresh = by[("missing_values", False)]
    assert (fresh.type, fresh.verification, fresh.warnings) == ("fact", "verified", ["7"])
    assert fresh.method == "missing_values@1" and fresh.version["data_version"] == new.id
    own = by[("own_check", False)]
    assert (own.type, own.verification) == ("calculation", "verified")  # code computed it
    assert by[("bare_claim", False)].verification == "unchecked"  # nothing backs it
    meaning, quoted = [e for e in made["entries"] if e.id.startswith("columnmeaning")]
    # the words are in the document; that they mean this is the assistant's reading
    assert (quoted.verification, quoted.source["quote"]) == ("unchecked", "the")
    assert "quote was found" in quoted.limitation and "assistant judged" in quoted.limitation
    assert (meaning.type, meaning.verification, meaning.limitation) == (
        "inference",
        "unchecked",
        "no source",
    )
    (ran,) = [e for e in made["entries"] if e.id == run.id]
    assert (ran.type, ran.method, ran.verification) == ("calculation", "python a.py", "verified")

    assert not any(e.source.get("check") == "little_mcar" for e in made["entries"])
    (skipped,) = [x for x in made["limitations"] if x["kind"] == "check_skipped"]
    assert "little_mcar" in skipped["text"] and "too few rows" in skipped["text"]
    shown = registry(made, [], [], type="fact", verification=None, stale=False)
    assert shown["counts"]["stale"] == 1 and shown["counts"]["total"] == 7
    assert [e["source"]["check"] for e in shown["entries"]] == ["missing_values", "bare_claim"]


def test_a_moment_read_from_a_source_is_shown_beside_the_quote_and_as_a_reading():
    made = Statement("age", "timing", "before_outcome", "sourced", "the", "sha", "document:sha")
    # the person reads the record's summary; Design and Question read ``stated``
    for said in (_summary(made), *stated(standing([made]))):
        assert (
            "known before the outcome" in said and "the assistant read it from this quote" in said
        )
        assert "“the”" in said or ": the)" in said
