import hashlib
from types import SimpleNamespace

import pytest

from logos_experiment_design.publication import publish
from logos_experiment_design.publication.experiment_index import ExperimentIndex


class DocumentStore:
    def __init__(self, path, *, complete=True):
        self.path = path
        self.document = "# Study\r\n\r\nTiếng Việt — exact.\r\n"
        self.state = SimpleNamespace(
            run_id="experiment-design-test",
            attempt=1,
            plan_stage=4,
            plan_name="revised_plan.md",
            plan_hash=hashlib.sha256(self.document.encode()).hexdigest(),
            review_complete=complete,
            approval="pending",
            status="AWAITING_RESEARCHER",
        )
        self.index = ExperimentIndex.model_validate(
            {
                "plan_sha256": hashlib.sha256(self.document.encode()).hexdigest(),
                "experiments": [
                    {
                        "experiment_id": "E1",
                        "type": "base",
                        "hypothesis_ids": ["H1"],
                        "datasets": [],
                        "baselines": [],
                        "metrics": [],
                        "controls": [],
                        "plan_section": "## E1",
                    }
                ],
            }
        )
        self.valid_stages = {4, 5, 6}
        self.recorded = []

    def read(self, stage, name):
        if name == "index.json":
            return self.index.model_dump_json(by_alias=True)
        return self.document

    def valid(self, stage):
        return stage in self.valid_stages

    def write(self, stage, name, text):
        target = self.path / f"stage-{stage:02d}" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(text.encode())
        return target

    def complete(self, stage, inputs, outputs):
        self.valid_stages.add(stage)

    def events(self):
        return self.recorded


def test_pending_acceptance_publishes_exact_bytes(tmp_path):
    store = DocumentStore(tmp_path / "run")
    result = publish(store)
    assert result.read_bytes() == store.document.encode()
    assert store.state.approval == "pending"


def test_incomplete_requires_explicit_draft_and_exposes_gaps(tmp_path):
    store = DocumentStore(tmp_path / "run", complete=False)
    with pytest.raises(ValueError, match="incomplete"):
        publish(store)
    result = publish(store, allow_draft=True)
    assert result.read_bytes() == store.document.encode()
    assert "incomplete" in (result.parent / "publication.json").read_text()


@pytest.mark.parametrize("change", ["plan", "final_review"])
def test_stale_document_or_review_cannot_publish_complete(tmp_path, change):
    store = DocumentStore(tmp_path / "run")
    if change == "plan":
        store.document += "changed"
    else:
        store.valid_stages.remove(5)
    with pytest.raises(ValueError):
        publish(store)


def test_invalidated_review_does_not_publish_old_approval(tmp_path):
    store = DocumentStore(tmp_path / "run", complete=False)
    store.state.approval = "approved"
    target = publish(store, allow_draft=True)
    import json

    assert json.loads((target.parent / "publication.json").read_text())["approval"] == "pending"
