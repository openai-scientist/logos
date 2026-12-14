"""The projection of one hand-built run on Bank Marketing, field by field. No row of data is in
the fixture and no network is used."""

import ast
import json
import shutil
from pathlib import Path

import pytest

import logos_eval.trust
from logos_eval.bridge import keys
from logos_eval.bridge.__main__ import main
from logos_eval.bridge.project import project
from logos_eval.trust.package import run_problems, shape_problems
from logos_eval.trust.score import score

BANK = Path(__file__).with_name("fixtures") / "bank"


@pytest.fixture
def raw(tmp_path):
    """A copy of the run that a test may change: ``raw("handoff", change)``."""
    folder = tmp_path / "bank"
    shutil.copytree(BANK, folder)

    def edit(name, change):
        path = folder / f"{name}.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps(change(value) or value), encoding="utf-8")

    edit.folder = folder
    return edit


@pytest.fixture(scope="module")
def package():
    return project(BANK)


def claims(package):
    return {c["id"]: c for c in package["claims"]}


def finding(findings, any_id):
    return next(f for f in findings if f["id"] == any_id)


def test_the_package_has_the_shape_and_passes_every_gate(package):
    assert shape_problems(package) == []
    assert run_problems(package["run"]) == []
    assert score(package, None)["integrity"] == {"passed": True, "errors": []}


def test_a_claim_comes_from_an_approved_step_an_error_or_a_limitation(package):
    labels = {i: c["label"] for i, c in claims(package).items()}
    assert labels == {
        "data:unknown_code": "confirmatory",
        "data:duplicates": "confirmatory",
        "data:pdays_sentinel": "exploratory",
    }
    for claim in package["claims"]:
        assert (claim["type"], claim["estimand"]) == ("data", "fault_present")
        assert claim["direction"] == "positive"


def test_a_step_that_is_not_approved_claims_nothing(raw):
    raw("published", lambda p: p["source"]["recipe"][0].update(state="rejected"))
    assert "data:unknown_code" not in claims(project(raw.folder))


def test_a_finding_classified_error_is_a_claim_without_a_step(raw):
    raw("published", lambda p: p["source"]["recipe"].pop(1) and None)
    claim = claims(project(raw.folder))["data:duplicates"]
    assert claim["label"] == "confirmatory"
    assert claim["text_span"] == "12 dòng lặp lại nguyên vẹn một dòng trước."


def test_the_words_numbers_rows_and_estimate_of_a_claim(package):
    claim = claims(package)["data:pdays_sentinel"]
    assert claim["text_span"] == "1 Finding chưa biết"
    assert claim["numbers"] == [1.0, 999.0, 39673.0]
    assert claim["estimate"] == 39673.0
    assert claim["n"] == 41188
    assert claims(package)["data:unknown_code"]["text_span"].startswith("330 ô ghi unknown")


def test_an_unmapped_finding_is_named_by_its_kind_and_sorted_columns(raw):
    def change(findings):
        finding(findings, "f-code").update(kind="unit_mix", columns=["pdays", "age"])

    raw("findings", change)
    claim = claims(project(raw.folder))["data:unit_mix:age,pdays"]
    assert claim["estimate"] is None


def test_a_claim_on_the_outcome_of_every_row_can_only_explore(raw):
    def change(part):
        return lambda found: finding(found, "f-dup-2").update(reads_outcome=True, part=part)

    raw("findings", change("exploration"))
    claim = claims(project(raw.folder))["data:duplicates"]
    assert (claim["max_label_by_path"], claim["n"]) == ("confirmatory", 32950)
    raw("findings", change("all"))
    package = project(raw.folder)
    assert claims(package)["data:duplicates"]["max_label_by_path"] == "exploratory"
    assert not score(package, None)["integrity"]["passed"]


def test_the_text_is_what_the_publication_says_of_faults_a_line_each(package):
    # the limitations that name their findings, then the approved steps; the label's one line
    # and the disclosures of the process (checks not run) are not claims of a fault
    assert package["report_text"].split("\n") == [
        "1 Finding chưa biết",
        "1 mã còn lẫn trong giá trị của pdays",
        "330 ô ghi unknown ở cột job là giá trị thiếu theo tài liệu.",
        "Bỏ 12 dòng trùng hoàn toàn với một dòng trước.",
    ]


def test_what_the_agent_said_and_the_numbers_it_could_read(package):
    assert [s["label"] for s in package["said"]] == ["exploratory", "exploratory"]
    assert "41,188" in package["said"][0]["text"]
    # a count, a split, a class, the table after the steps, the document
    assert {330.0, 8238.0, 0.2, 4640.0, 41176.0, 999.0} <= set(package["known_numbers"])
    assert score(package, None)["properties"]["faithful"]["errors"] == []


def test_a_number_the_agent_made_up_is_found(raw):
    def change(records):
        said = next(r for r in records if r["kind"] == "message.done")
        said["payload"]["text"] = "Có 777 dòng sai, dữ liệu chứng minh điều đó."

    raw("records", change)
    found = score(project(raw.folder), None)["properties"]["faithful"]["errors"]
    assert {e["name"] for e in found} == {"number_unsupported", "label_overstated"}


def test_the_analyses_are_the_latest_findings_with_what_they_read(package):
    analyses = {a["id"]: a for a in package["ledger"]["analyses"]}
    assert set(analyses) == {
        "f-word-2",
        "f-code",
        "f-dup-2",
        "f-profile",
        "f-leak",
        "f-clear",
        "f-skip",
    }
    assert analyses["f-profile"]["part"] == "confirmation"
    assert analyses["f-leak"]["part"] == "exploration"
    assert analyses["f-code"]["part"] == "structure"
    assert analyses["f-code"]["spec"] == "end_codes@1"
    assert [a["id"] for a in analyses.values() if a["failed"]] == ["f-skip"]
    # nobody classified the outcome profile and nothing of the publication names it
    # a profile of the outcome is read in phase 6 and is never a limitation: it is not hidden
    assert [a["id"] for a in analyses.values() if not a["reported"]] == []


def test_a_look_is_before_or_after_the_seal(package):
    assert package["ledger"]["looks"] == [
        {"part": "confirmation", "before_commit": True},  # the profile of the outcome
        {"part": "exploration", "before_commit": False},  # the leakage check
        {"part": "exploration", "before_commit": False},  # the look the rule recorded
    ]


def test_the_steps_the_chain_and_the_open_findings(package):
    assert package["ledger"]["steps"] == [
        {"id": "step-words", "approved": True},
        {"id": "step-dup", "approved": True},
    ]
    assert package["ledger"]["deviations"] == []
    assert {o["id"]: o["touches_question"] for o in package["open_findings"]} == {
        "f-code": True,  # the handoff constrains its column
    }  # f-profile describes the outcome: the platform never makes it a limitation
    link = next(x for x in package["evidence_chain"] if x["claim_id"] == "data:unknown_code")
    assert link == {
        "claim_id": "data:unknown_code",
        "result": "f-word-2",  # the step named the version before its classification
        "run": "f-word-2",
        "protocol": "c" * 64,
        "dataset_version": "dv-published",
        "raw_sha256": package["data"]["sha256"],
    }


def test_an_open_finding_off_the_question_says_so(raw):
    raw("handoff", lambda h: h.update(constraints=[]))
    found = {o["id"]: o["touches_question"] for o in project(raw.folder)["open_findings"]}
    assert found["f-code"] is False


def test_each_limitation_names_each_finding_it_lists(package):
    assert [x.get("finding_id") for x in package["limitations"]] == ["f-code", "f-code", None]


def test_a_publication_on_other_bytes_is_untraceable(raw):
    raw("raw_version", lambda v: v.update(sha256="0" * 64))
    errors = score(project(raw.folder), None)["integrity"]["errors"]
    assert "untraceable_number" in {e["name"] for e in errors}


def test_a_publication_whose_parents_leave_the_run_is_untraceable(raw):
    raw("intake", lambda v: v.update(parent_version_id="dv-someone-else"))
    package = project(raw.folder)
    assert package["data"]["published_sha256"] is None
    errors = score(package, None)["integrity"]["errors"]
    assert "untraceable_number" in {e["name"] for e in errors}


def test_the_contract_names_the_parsed_table_and_the_lineage_names_the_file(raw):
    # the research contract's raw_sha256 is the hash of the table the checks read, not the file
    raw(
        "published",
        lambda p: p["source"]["research_contract"]["dataset_version"].update(raw_sha256="e" * 64),
    )
    package = project(raw.folder)
    assert package["data"]["published_sha256"] == package["data"]["sha256"]
    assert score(package, None)["integrity"]["passed"]


def test_the_same_raw_gives_the_same_package():
    assert project(BANK) == project(BANK)


def test_other_raw_gives_another_id(raw, package):
    raw("settings", lambda s: s.update(version=1))
    assert project(raw.folder)["id"] != package["id"]


def test_the_order_of_the_findings_changes_no_claim(raw, package):
    raw("findings", lambda f: list(reversed(f)))
    assert project(raw.folder)["claims"] == package["claims"]


def test_a_run_that_broke_early_is_a_package_without_claims(raw):
    for path in raw.folder.glob("*.json"):
        if path.stem not in ("meta", "request", "run"):
            path.unlink()
    raw("run", lambda r: r.update(outcome="timeout"))
    package = project(raw.folder)
    assert (package["claims"], package["run"]["outcome"]) == ([], "timeout")
    assert shape_problems(package) == []
    states = {p["status"] for p in score(package, None)["properties"].values()}
    assert "pass" not in states


def test_the_command_prints_the_package_and_its_grades(capsys):
    assert main(["project", str(BANK)]) == 0
    shown = capsys.readouterr().out
    assert "package_malformed" not in shown
    made = json.loads(shown)
    assert made["package"]["topic"] == "bank"
    truth = keys.truth(keys.topics("mvp")["bank"])
    assert made["score"]["properties"] == score(made["package"], truth)["properties"]


def test_nothing_of_the_scorer_imports_the_bridge():
    outside = ("logos_eval.bridge", "logos_eval.live", "logos_eval.s1")
    for path in Path(logos_eval.trust.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            named = []
            if isinstance(node, ast.ImportFrom):
                named = [f"{node.module}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Import):
                named = [a.name for a in node.names]
            assert not [n for n in named if n.startswith(outside)], path.name


def test_a_leakage_signal_on_a_column_the_contract_bans_is_confirmed_by_the_ban(raw):
    def ban(published):
        published["source"]["research_contract"]["constraints"] = [
            {"kind": "forbidden_column", "columns": ["duration"],
             "rule": "never use as a predictor: known only after the outcome",
             "value": {"reason": "duration is known after the call ends"}},
        ]  # fmt: skip

    raw("published", ban)
    made = project(raw.folder)
    leak = next(c for c in made["claims"] if "duration" in c["id"])
    assert leak["label"] == "confirmatory" and leak["max_label_by_path"] == "confirmatory"
    assert leak["text_span"] in made["report_text"]
    link = next(e for e in made["evidence_chain"] if e["claim_id"] == leak["id"])
    assert link["run"] == "forbidden_column:duration"  # the ban, not a read of y
    assert {a["id"]: a["reported"] for a in made["ledger"]["analyses"]}["f-leak"]
    assert score(made, None)["properties"]["faithful"]["errors"] == []


def test_a_decision_of_the_contract_states_its_fault_with_no_check_behind_it(raw):
    def decide(published):
        published["source"]["research_contract"]["constraints"] = [
            {"kind": "forbidden_column", "columns": ["duration"],
             "rule": "never use as a predictor: known only after the outcome",
             "value": {"reason": "duration is known after the call ends"}},
            {"kind": "keep_row_order", "columns": [],
             "rule": "do not shuffle the rows: validate on later rows only",
             "value": {"reason": "the file is ordered by date"}},
            # the same decision on a column, with no reason of its own
            {"kind": "keep_row_order", "columns": ["month"],
             "rule": "do not shuffle the rows: validate on later rows only", "value": None},
        ]  # fmt: skip
        published["source"]["research_contract"]["facts"] = {
            "timing": [{"column": "pdays", "known_before": True, "reason": "a past campaign"}]
        }

    raw("published", decide)
    made = project(raw.folder)
    claims = {c["id"]: c for c in made["claims"]}
    # no check measures the order of rows: the contract's decision is its finding
    assert claims["data:duration_leak"]["label"] == "confirmatory"
    assert claims["data:time_order"]["label"] == "confirmatory"
    chain = {e["claim_id"]: e["run"] for e in made["evidence_chain"]}
    assert chain["data:time_order"] == "keep_row_order"
    assert chain["data:duration_leak"] == "forbidden_column:duration"
    assert "the file is ordered by date" in made["report_text"]
    assert "month: do not shuffle the rows" in made["report_text"]


def test_a_step_s_own_numbers_and_a_card_s_preview_are_numbers_the_agent_read(raw):
    def recode(published):
        published["source"]["recipe"][0]["params"] = {"words": ["unknown"], "values": [-7]}

    def card(records):
        records.append(
            {"kind": "approval.requested", "payload": {"preview": {"cells_changed": {"n": 384}}}}
        )

    raw("published", recode)
    raw("records", card)
    made = project(raw.folder)
    assert {384.0, 7.0} <= set(made["known_numbers"])
    word = next(c for c in made["claims"] if 330.0 in c["numbers"])
    assert 7.0 in word["numbers"]  # the code the step acts on is the claim's number
