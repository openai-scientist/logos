"""What the engine writes for the zip fixture follows the contract and leaks no data row."""

import hashlib
import json

from logos_contract import PLATFORM_DATASET
from logos_contract.artifacts import DATASET_BRIEF, DataCard, DatasetBrief
from logos_engine.testing import EngineHarness

from logos_dataset.engine import build_spec
from tests.fakes import ScriptedLLM
from tests.fixtures import make
from tests.integration.test_flow import dataset_params, published


async def test_artifacts_validate_and_hold_no_comment_or_email_value(tmp_path):
    content = make.so_zip_bytes()
    frame = make.so_frame()
    llm = ScriptedLLM()
    async with EngineHarness(
        build_spec(),
        tmp_path / "runs",
        client_factory=llm,
        settings={"explore": False, "suggest": False},
    ) as h:
        ref = h.platform.add_input(PLATFORM_DATASET, content)
        run_id = await h.create(
            "auto", inputs={"artifacts": [ref], "params": dataset_params(content)}
        )
        await h.wait_phase(run_id, "published")
        await h.wait_delivered(run_id)
        card_bytes = published(h, "dataset.data_card/v1")
        markdown = published(h, "dataset.data_card_markdown/v1").decode()
        brief_bytes = published(h, DATASET_BRIEF)
        brief_markdown = published(h, "dataset.brief_markdown/v1").decode()
        kept = ("profile.json", "ingest.json", "describe.json", "questions.json")
        stored = {name: list((h.runs_root / run_id).rglob(name)) for name in kept}
        stored = {name: [p.read_text("utf-8") for p in paths] for name, paths in stored.items()}
    card = DataCard.model_validate_json(card_bytes)
    brief = DatasetBrief.model_validate_json(brief_bytes)
    assert hashlib.sha256(content).hexdigest() == card.source.sha256
    assert brief.data_card_sha256 == hashlib.sha256(card_bytes).hexdigest()
    published_text = card_bytes.decode() + markdown + brief_bytes.decode() + brief_markdown
    everything = published_text + json.dumps(stored) + llm.prompts()
    assert llm.calls  # the model was asked, so its prompts were checked
    for column in ("Comment", "Email"):
        for value in frame[column]:
            assert value not in everything
    assert "NaN" not in published_text
