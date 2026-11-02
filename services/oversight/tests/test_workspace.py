import json

from logos_contract import ConsultArtifact
from logos_contract.handoff import EvidenceBundle, NextStepKind

from logos_oversight.workspace import PAGE, Workspace
from tests.helpers import KEY, FakePlatform, ref

PLAN = (
    "# Experiment plan\n\nIntro.\n\n## Datasets\nNatural Questions.\n\n### Splits\nDev only.\n\n"
    "## Analysis plan\nPaired bootstrap.\n" + "x" * (PAGE + 100)
)


def _workspace(content: bytes, schema="experiment_design.exp_plan/v1"):
    r = ConsultArtifact.model_validate(ref("p1", content, schema=schema, role="primary"))
    return Workspace([r], KEY, transport=FakePlatform({"p1": content}).transport)


async def test_long_markdown_overview_lists_sections_then_pages():
    ws = _workspace(PLAN.encode())
    overview = await ws.read("p1")
    assert overview.startswith("Sections (read one with section=<title>):")
    assert "## Analysis plan" in overview and "offset=8000" in overview


async def test_markdown_section_includes_subsections_and_stops_at_a_peer():
    ws = _workspace(PLAN.encode())
    section = await ws.read("p1", "datasets")
    assert "Natural Questions" in section and "Dev only." in section
    assert "Paired bootstrap" not in section
    missing = await ws.read("p1", "Budget")
    assert missing.startswith("No section matching 'Budget'")


async def test_unknown_artifact_is_an_error_the_agent_can_read():
    ws = _workspace(b"{}")
    try:
        await ws.read("nope")
    except Exception as exc:  # noqa: BLE001
        assert "list_artifacts" in str(exc)
    else:
        raise AssertionError("expected an error")


async def test_the_records_overview_lists_every_record_and_the_next_step():
    doc = {
        "schema": "evidence.records/v1",
        "engine_run_id": "e1",
        "records": [
            {
                "record_id": "e1/X1",
                "analysis_id": "X1",
                "verdict": "not_supported",
                "grade": "B",
                "p_adj": 0.2,
            },
            {
                "record_id": "e1/X2",
                "analysis_id": "X2",
                "verdict": "supported",
                "grade": "A",
                "p_adj": None,
            },
        ],
    }
    bundle = EvidenceBundle(id="b1", version=1, next_step=NextStepKind.replicate)
    contents = {
        "p1": json.dumps(doc).encode(),
        "b1": json.dumps(bundle.model_dump(mode="json")).encode(),
    }
    refs = [
        ConsultArtifact.model_validate(
            ref("p1", contents["p1"], schema="evidence.records/v1", role="primary")
        ),
        ConsultArtifact.model_validate(
            ref("b1", contents["b1"], schema="execution.bundle/v1", role="other")
        ),
    ]
    ws = Workspace(refs, KEY, transport=FakePlatform(contents).transport)
    lines = (await ws.read("p1")).splitlines()
    assert "e1/X1 | X1 | not_supported | B | 0.2" in lines
    assert "e1/X2 | X2 | supported | A | None" in lines
    assert lines[-1] == "next step: replicate"


async def test_a_records_artifact_that_is_not_a_json_object_is_counted_as_unreadable():
    good = json.dumps({"schema": "evidence.records/v1", "engine_run_id": "e1", "records": []})
    blobs = {
        "ok": good.encode(),
        "text": b"not json at all",
        "list": b"[1, 2]",
        "binary": bytes([255, 254, 0]),
        "gone": b"{}",
    }
    refs = [
        ConsultArtifact.model_validate(
            ref(name, content, schema="evidence.records/v1", role="other")
        )
        for name, content in blobs.items()
    ]
    served = {k: v for k, v in blobs.items() if k != "gone"}
    ws = Workspace(refs, KEY, transport=FakePlatform(served).transport)
    found, unreadable = await ws.all_evidence_records()
    assert [d["engine_run_id"] for d in found] == ["e1"]
    assert unreadable == 4
    assert await ws.all_evidence_records() == (found, 4)  # a second call starts from zero
