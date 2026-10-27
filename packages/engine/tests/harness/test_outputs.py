import json
from dataclasses import replace

import pytest
from logos_contract.base import ContractModel

from logos_engine import SpecError
from logos_engine.harness import to_engine_spec
from logos_engine.testing import EngineHarness, FakeLLMFactory

from .toy_engine import GOOD_REPLIES, TOY, Report, published


class Extra(ContractModel):
    note: str


def _extra(ws) -> Extra:
    return Extra(note=ws.get("greeting")["text"])


def _none(ws) -> None:
    return None


def _text(ws) -> str:
    return f"# Report\n\n{ws.get('greeting')['text']}\n"


def _document(ws) -> dict:
    return {"greeting": ws.get("greeting")["text"]}


def _factory() -> FakeLLMFactory:
    return FakeLLMFactory(tool_replies={"stage": GOOD_REPLIES})


def _uploaded(h) -> dict[str, dict]:
    return {m.filename: json.loads(c) for m, c in h.platform.artifacts.values()}


async def test_extra_outputs_are_written_after_the_hand_off_and_a_none_builder_is_skipped(tmp_path):
    outputs = [("extra.json", "toy.extra/v1", _extra), ("absent.json", "toy.absent/v1", _none)]
    spec = to_engine_spec(replace(TOY, outputs=outputs))
    assert set(spec.output_schemas) == {"report.json", "extra.json", "absent.json"}
    async with EngineHarness(spec, tmp_path, client_factory=_factory()) as h:
        run = await h.create(mode="light")
        await h.wait_phase(run, "published")
        await h.wait_delivered(run)
        assert published(h)[1] == Report(greeting="Hello world").model_dump(mode="json")
        files = _uploaded(h)
        assert files["extra.json"] == {"note": "Hello world"}
        assert "absent.json" not in files


async def test_a_builder_may_return_text_or_a_dict_written_as_they_are(tmp_path):
    outputs = [
        ("report.md", "toy.report_markdown/v1", _text),
        ("doc.json", "toy.doc/v1", _document),
    ]
    spec = to_engine_spec(replace(TOY, outputs=outputs))
    async with EngineHarness(spec, tmp_path, client_factory=_factory()) as h:
        run = await h.create(mode="light")
        await h.wait_phase(run, "published")
        await h.wait_delivered(run)
        uploaded = {m.filename: c for m, c in h.platform.artifacts.values()}
        assert uploaded["report.md"] == b"# Report\n\nHello world\n"
        assert json.loads(uploaded["doc.json"]) == {"greeting": "Hello world"}


def test_an_extra_output_with_the_hand_off_file_name_is_refused():
    with pytest.raises(SpecError, match="report.json"):
        to_engine_spec(replace(TOY, outputs=[("report.json", "toy.extra/v1", _extra)]))
