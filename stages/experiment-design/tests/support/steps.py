"""Run contexts and hypothesis documents for the step tests."""

import json
from types import SimpleNamespace

from logos_contract import HYPOTHESIS_HYPOTHESES, ArtifactRef
from logos_contract.artifacts import DATASET_DATA_CARD
from logos_engine import InputFile, TokenBudget, UsageMeter

from logos_experiment_design.config import ExperimentDesignSettings
from logos_experiment_design.contracts import Profile
from logos_experiment_design.workspace import Workspaces
from tests.support.case import PARAMS
from tests.support.data_card import card_body


def _ref(schema, artifact_id="a1"):
    return ArtifactRef.model_validate(
        {
            "artifact_id": artifact_id,
            "schema": schema,
            "version": 1,
            "sha256": "0" * 64,
            "download_url": "http://x/" + artifact_id,
        }
    )


def make_ctx(tmp_path, documents, *, params=None, decisions=None, feedback=(), history=()):
    inputs = []
    for n, (schema, body) in enumerate(documents):
        path = tmp_path / f"in{n}.json"
        path.write_text(body if isinstance(body, str) else json.dumps(body), encoding="utf-8")
        inputs.append(InputFile(_ref(schema, f"a{n}"), path))
    old = []
    for n, (schema, body) in enumerate(history):
        path = tmp_path / f"old{n}.md"
        path.write_text(body, encoding="utf-8")
        old.append(InputFile(_ref(schema, f"h{n}"), path))
    request = SimpleNamespace(inputs=SimpleNamespace(decisions=decisions, feedback=list(feedback)))
    return SimpleNamespace(
        inputs=inputs, history=old, params=PARAMS if params is None else params, request=request
    )


TYPED = {"prediction": "> 0", "falsify": {"text": "No gain", "zone": [None, 0], "unit": "points"}}
HYPOTHESES = {
    "hypotheses": [
        {
            "id": "H1",
            "statement": "First",
            "evidence_refs": ["c1"],
            "predictions": ["p1", "p2"],
            **TYPED,
        },
        {"id": "H2", "statement": "Second", **TYPED},
    ]
}


WITH_CARD = [(HYPOTHESIS_HYPOTHESES, HYPOTHESES), (DATASET_DATA_CARD, card_body())]


def run_ctx(tmp_path, documents):
    tmp_path.mkdir(parents=True, exist_ok=True)
    ctx = make_ctx(tmp_path, documents)
    ctx.run_id = "run-1"
    ctx.settings = ExperimentDesignSettings()
    ctx.limits = SimpleNamespace(max_auto_revisions=2)
    ctx.budget = TokenBudget(100_000, name="stage")
    ctx.usage = UsageMeter()
    ctx.profile = Profile()
    return ctx


def open_run(tmp_path, documents):
    ctx = run_ctx(tmp_path / "in", documents)
    return ctx, Workspaces(tmp_path / "ws").open(ctx, create=True, listen=False)
