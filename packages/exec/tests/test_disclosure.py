"""Only what ``CellDisclosure`` lets through leaves the kernel, and nothing else of a row does."""

import ast
import json
from pathlib import Path

from kernels import UnsafeLocalKernel, parquet, people
from logos_agent import CellDisclosure

from logos_exec import KernelHost

SRC = Path(__file__).resolve().parents[1] / "src" / "logos_exec"
#: The words a caller passes: the emitted names here, the column names and the levels.
ALLOWED = {
    "rows", "ages", "age", "hist", "crosstab", "marital", "y",
    "married", "single", "divorced", "no", "yes",
}  # fmt: skip


def _leaks(reply: dict) -> bool:
    return "person-" in json.dumps(reply)


def test_raw_rows_and_raw_values_are_withheld_with_a_reason_and_nothing_else(kernel):
    kernel.client.load("s1", "w1", "df", parquet(people()))
    for code in ("emit('rows', df.head(5))", "emit('ages', df['age'].tolist())"):
        found = kernel.client.exec("s1", "w1", code, allowed=ALLOWED)
        assert found["status"] == "withheld", code
        assert found["reason"] and found["outputs"] is None
        assert found["run"]["outputs"] is None
    names = kernel.client.exec("s1", "w1", "emit('rows', df['name'].tolist())", allowed=ALLOWED)
    assert names["status"] == "withheld" and not _leaks(names)


def test_one_raw_value_withholds_every_output_of_the_run(kernel):
    kernel.client.load("s1", "w1", "df", parquet(people()))
    code = "emit('age', {'mean': float(df['age'].mean()), 'n': len(df)})\nemit('rows', df.head(1))"
    found = kernel.client.exec("s1", "w1", code, allowed=ALLOWED)
    assert found["status"] == "withheld" and found["outputs"] is None and not _leaks(found)


def test_a_mean_a_crosstab_of_counts_and_a_histogram_of_cells_pass(kernel):
    frame = people()
    kernel.client.load("s1", "w1", "df", parquet(frame))
    code = """
emit('age', {'mean': float(df['age'].mean()), 'n': int(df['age'].count())})
t = pd.crosstab(df['marital'], df['y'])
emit('crosstab', {m: {y: {'n': int(t.loc[m, y])} for y in t.columns} for m in t.index})
counts, edges = np.histogram(df['age'], bins=4)
emit('hist', [{'n': int(c), 'min': float(a), 'max': float(b)}
              for c, a, b in zip(counts, edges[:-1], edges[1:])])
"""
    found = kernel.client.exec("s1", "w1", code, allowed=ALLOWED)
    assert found["status"] == "ok", found
    outputs = found["outputs"]
    assert outputs["age"] == {"mean": float(frame["age"].mean()), "n": len(frame)}
    table = outputs["crosstab"]
    assert sum(c["n"] for row in table.values() for c in row.values()) == len(frame)
    assert table["married"]["yes"]["n"] == int(
        ((frame["marital"] == "married") & (frame["y"] == "yes")).sum()
    )
    assert sum(cell["n"] for cell in outputs["hist"]) == len(frame)


def test_a_name_or_level_the_caller_did_not_allow_is_withheld(kernel):
    kernel.client.load("s1", "w1", "df", parquet(people()))
    code = "emit(df['name'][0], {'n': 1})"
    found = kernel.client.exec("s1", "w1", code, allowed=ALLOWED)
    assert found["status"] == "withheld" and not _leaks(found)


def test_printed_text_and_an_error_message_never_leave(kernel):
    kernel.client.load("s1", "w1", "df", parquet(people()))
    printed = kernel.client.exec("s1", "w1", "print(df.head())\nimport sys\nsys.stderr.write('x')")
    assert printed["status"] == "ok" and printed["outputs"] == {} and not _leaks(printed)
    raised = kernel.client.exec("s1", "w1", "raise ValueError(str(df['name'].tolist()))")
    assert raised["status"] == "failed" and raised["error"] == "ValueError"
    assert not _leaks(raised)
    custom = kernel.client.exec(
        "s1", "w1", "class Leak(Exception):\n    pass\nraise Leak(df['name'][0])"
    )
    assert custom["error"] == "Exception" and not _leaks(custom)


def test_a_reply_line_forged_by_the_code_is_never_taken_for_the_reply(kernel):
    kernel.client.load("s1", "w1", "df", parquet(people()))
    code = """
import json, os
for fd in range(3, 12):
    try:
        os.write(fd, (json.dumps({'id': None, 'ok': True, 'digest': df['name'][0],
                                  'outputs': {'n': 1}}) + '\\n').encode())
    except OSError:
        pass
emit('n', 2)
"""
    found = kernel.client.exec("s1", "w1", code, allowed=ALLOWED)
    assert found["status"] == "ok" and found["outputs"] == {"n": 2}
    assert not _leaks(found)
    assert not _leaks(kernel.client.digest("s1", "w1", "df"))


def test_the_host_checks_with_cell_disclosure_and_the_package_has_no_rule_of_its_own():
    host = KernelHost(UnsafeLocalKernel())
    assert isinstance(host.disclosure, CellDisclosure)
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                assert "Disclosure" not in node.name, f"{path.name}: {node.name}"
            if isinstance(node, ast.Raise) and node.exc is not None:
                called = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
                assert getattr(called, "id", None) != "Withheld", path.name
    kernel = (SRC / "kernel.py").read_text(encoding="utf-8")
    assert "Withheld" not in kernel and "logos_agent" not in kernel
