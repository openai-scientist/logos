from logos_execution.report.figures import figure_data
from logos_execution.report.package import replicator_report, result_sha256
from tests.report import scenario
from tests.report import support as s


def test_package_holds_lock_programs_seeds_files_split_versions_and_envelope_hashes():
    p = scenario.parts()
    package = p["package"]
    lock = s.lock()
    assert package["lock"]["id"] == lock.id
    assert package["lock"]["program_hash"] == lock.program_hash
    ids = [item["experiment_id"] for item in package["programs"]]
    assert ids == ["H1-main", "H1-fork-1", "H2-main", "H2-fork-1", "H3-main", "H3-fork-1"]
    assert all(len(item["program_sha256"]) == 64 for item in package["programs"])
    assert package["programs"][0]["program"]["experiment_id"] == "H1-main"
    assert package["seeds"] == {"permutation": 7}
    assert package["file_sha256"] == {"primary": "a" * 64, "validation": "b" * 64}
    assert package["split_digest"] == lock.split_digest
    assert set(package["library_versions"]) == {
        "logos-analysis",
        "logos-tables",
        "numpy",
        "pandas",
        "statsmodels",
    }
    assert package["library_versions"]["numpy"]
    assert package["envelope_result_sha256"]["H1-main"] == result_sha256(p["results"]["H1-main"])
    assert "H1-nc" in package["envelope_result_sha256"]


def test_the_replicator_compares_hashes_then_and_now():
    p = scenario.parts()
    same = replicator_report(p["package"], p["results"])
    assert same["all_equal"] is True
    assert all(e["then"] == e["now"] and e["equal"] for e in same["entries"])

    rerun = {**p["results"], "H1-main": s.result("H1-main", "H1", s.TRIVIAL)}
    del rerun["H2-main"]
    report = replicator_report(p["package"], rerun)
    by_id = {e["entry_id"]: e for e in report["entries"]}
    assert report["all_equal"] is False
    assert (
        by_id["H1-main"]["equal"] is False and by_id["H1-main"]["then"] != by_id["H1-main"]["now"]
    )
    assert by_id["H2-main"] == {
        "entry_id": "H2-main",
        "then": p["package"]["envelope_result_sha256"]["H2-main"],
        "now": None,
        "equal": False,
    }
    assert by_id["H3-main"]["equal"] is True


def test_a_slot_without_its_data_is_missing_and_nothing_is_invented():
    plan = s.plan()
    out = {f["slot_id"]: f for f in figure_data(plan, {}, {})}
    assert out["F1"] == {"slot_id": "F1", "missing": "no dry run recorded the rows at each filter"}
    assert "H1-main has no estimate" in out["F2"]["missing"]
    assert "data" not in out["F2"]
