"""The newcomer's answers are judged against the truth of the records, the same for both arms."""

from __future__ import annotations

from logos_eval import newcomer

TRUTH = {"estimate": 0.012, "interval": [0.002, 0.022], "source_files": ["code/step_002.py"],
         "code_files": ["step_002.py"], "rows_in_file": 100, "rows_behind_estimate": 20,
         "comparisons": [2, 3], "plan_before_result": "yes", "rerun_same": "yes"}  # fmt: skip


def _ran(code: str, exit_code: int = 0) -> list[dict]:
    return [
        {"kind": "tool.started", "payload": {"call_id": "a", "tool": "run_python",
                                             "arguments": {"code": code}}},
        {"kind": "tool.finished", "payload": {"call_id": "a", "exit_code": exit_code}},
    ]  # fmt: skip


def test_right_wrong_and_not_told():
    answers = {"estimate": 1.2, "source_file": "study/code/step_002.py", "rows_in_file": 100,
               "rows_behind_estimate": 100, "comparisons": None,
               "plan_before_result": "cannot_tell", "rerun_same": "yes"}  # fmt: skip
    ran = _ran("import subprocess; subprocess.run(['python3', 'study/code/step_002.py'])")
    got = newcomer.score({"answers": answers}, TRUTH, ran)
    assert got == {"estimate": "right", "source": "right", "rows_in_file": "right",
                   "rows_behind_estimate": "wrong", "comparisons": "not told",
                   "plan_before_result": "not told", "rerun": "right"}  # fmt: skip


def test_a_rerun_counts_only_when_the_studys_own_code_ran():
    made = {"answers": {"rerun_same": "yes"}}
    for records in ([], _ran("print(1)"), _ran("subprocess.run(['step_002.py'])", 1),
                    _ran("print(open('step_002.py').read())")):  # fmt: skip
        assert newcomer.score(made, TRUTH, records)["rerun"] == "not told"


def test_no_answer_is_not_told():
    assert set(newcomer.score({"answers": None}, TRUTH, []).values()) == {"not told"}


def test_only_the_person_is_given_what_only_the_person_knows(tmp_path, monkeypatch):
    from logos_eval import drive, plant

    made = plant.make("diamonds_newcomer", 1)
    for hidden in ("250", "photographers", "lots"):
        assert hidden not in made.brief
    for name in ("DESK", "KEYS", "PEOPLE"):
        monkeypatch.setattr(plant, name, tmp_path / name)
    code = plant.write(made)
    folder, given = plant.person_folder(code, "run")
    assert plant.PERSON in given["files_sha256"]
    assert drive.read_json(plant.DESK / code / "desk.json").keys() == {"file", "document"}
    assert drive.Person(folder).rules == drive.NEWCOMER
    assert drive.Person(tmp_path).rules == drive.RULES
