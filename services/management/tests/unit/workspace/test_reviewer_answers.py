"""What a reviewer's own tools answer reaches it in a strict Workspace too: told that its point was
held back, it noted the same point again and again."""

from logos_agent.disclosure import CellDisclosure

from management.workspace.review import reviewer_tools


async def test_a_noted_point_is_confirmed_under_the_strict_disclosure():
    notes: list[dict] = []
    (point,) = reviewer_tools(notes, {}, [], lambda said: said)
    said = {"where": "limits", "text": "It says nothing of a gap.", "harm": "A reader is misled.",
            "evidence": ["run-1"], "level": "minor"}  # fmt: skip
    for count in (1, 2):
        made = await point.fn(**said)
        shown = CellDisclosure(5).check(made.data, allowed=frozenset(point.words))
        assert shown == {"noted": {"n": count}}
