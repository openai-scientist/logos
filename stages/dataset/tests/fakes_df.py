"""Data Formulator, replaced: an in-memory workspace and an agent that yields scripted events."""

from __future__ import annotations

from typing import Any


class FakeWorkspace:
    """Keeps the tables written to it, in memory."""

    tables: dict[str, Any] = {}

    def __init__(self, identity: str, workspace_path: Any = None):
        self.path = workspace_path

    def write_parquet(self, frame: Any, name: str) -> None:
        FakeWorkspace.tables[name] = frame.copy()


def table_events(rows: list[dict[str, Any]], code: str = "result_df = df.groupby('a').size()"):
    """The events of one analyst run: explore code, a derived table, a final text."""
    result = {
        "status": "ok",
        "code": code,
        "content": {"rows": rows, "virtual": {"row_count": len(rows)}},
        "refined_goal": {"chart": {"chart_type": "Bar Chart"}},
    }
    return [
        {
            "type": "tool_start",
            "tool": "execute_python_script",
            "purpose": "look",
            "code": "print(1)",
        },
        {"type": "tool_result", "tool": "execute_python_script", "status": "ok", "stdout": "1\n"},
        {"type": "result", "content": {"question": "Group sizes", "result": result}},
        {"type": "completion", "content": {"summary": "Groups differ."}},
    ]


def fake_df(events: list[dict[str, Any]]):
    """``(load_df, agent_class)``: every analyst run yields ``events``."""
    FakeWorkspace.tables = {}

    class FakeAgent:
        runs: list[str] = []

        def __init__(self, client: Any, workspace: Any, max_iterations: int):
            self.client = client

        def run(self, tables: list[dict[str, str]], question: str):
            FakeAgent.runs.append(question)
            yield from events

    return (lambda: (FakeAgent, FakeWorkspace)), FakeAgent
