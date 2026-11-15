"""The recompute package imports nothing of the pipeline."""

import ast
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src" / "logos_recompute"


def modules(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            found.add((node.module or "").split(".")[0])
    return found


def test_the_package_imports_no_other_package_of_the_workspace():
    imported = set().union(*(modules(p) for p in SOURCE.glob("*.py")))
    assert "numpy" in imported, "the parser found no import: the check would pass on any file"
    assert not [m for m in imported if m.startswith("logos_") and m != "logos_recompute"]
    # positive control: the matcher finds a pipeline import when one is written
    probe = Path(__file__).with_name("_probe.py")
    probe.write_text("from logos_contract import x\n", encoding="utf-8")
    try:
        assert modules(probe) == {"logos_contract"}
    finally:
        probe.unlink()
