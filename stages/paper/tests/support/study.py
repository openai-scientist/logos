"""The study the tests write a paper about: the hand-off objects of a live run on the 2025 Stack
Overflow Developer Survey (aggregates only, no data row), a workspace built from them without a
run, and a resolver that answers for every DOI without the network."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from logos_contract.handoff import (
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
    LiteratureBase,
    Lock,
)
from logos_engine.harness import Workspace

from logos_paper import names
from logos_paper.facts import build_facts, known_years
from logos_paper.figures import draw_figures
from logos_paper.lexicon import build_claims
from logos_paper.limitations import build_limitations
from logos_paper.literature import bibtex_fields, build_references
from logos_paper.settings import PaperSettings
from logos_paper.workspace import claims_json, put

FIXTURES = Path(__file__).resolve().parents[4] / "eval" / "fixtures" / "so2025"
FILES = {
    "bundle": ("evidence_bundle.json", EvidenceBundle, names.BUNDLE),
    "plan": ("analysis_plan.json", AnalysisPlan, names.PLAN),
    "lock": ("lock.json", Lock, names.LOCK),
    "snapshot": ("dataset_snapshot.json", DatasetSnapshot, names.SNAPSHOT),
    "literature": ("literature_base.json", LiteratureBase, names.LITERATURE),
}
MODELS = {"stage": "stage-model", "review": "review-model"}
#: The title of every record of the fixture, by DOI: what doi.org answers for it.
_TITLES = {
    fields["doi"]: fields.get("title", "")
    for fields in bibtex_fields(
        json.loads((FIXTURES / "literature_base.json").read_text(encoding="utf-8"))["bibtex"]
    ).values()
    if fields.get("doi")
}


@dataclass(frozen=True)
class Study:
    bundle: EvidenceBundle
    plan: AnalysisPlan
    lock: Lock
    snapshot: DatasetSnapshot
    literature: LiteratureBase

    def raw(self, key: str) -> bytes:
        return (FIXTURES / FILES[key][0]).read_bytes()


def load() -> Study:
    return Study(
        **{
            key: model.model_validate(json.loads((FIXTURES / name).read_text(encoding="utf-8")))
            for key, (name, model, _) in FILES.items()
        }
    )


def resolve(doi: str, timeout_seconds: float) -> dict[str, Any]:
    """CSL metadata for any DOI of the fixture's records, as doi.org answers it."""
    return {
        "title": _TITLES[doi],
        "author": [{"family": "Doe", "given": "Jane"}, {"family": "Roe", "given": "Rich"}],
        "issued": {"date-parts": [[2021]]},
        "container-title": "Journal of Work",
    }


class _Ctx:
    """The one thing a workspace needs from a run: somewhere to write its versions."""

    def __init__(self) -> None:
        self.files: dict[str, Any] = {}

    def write(self, name: str, value: Any) -> None:
        self.files[name] = value


def workspace(study: Study | None = None) -> Workspace:
    """A workspace as the prelude leaves it, built without a run."""
    study = study or load()
    ws = Workspace(_Ctx())
    for key in FILES:
        put(ws, key, getattr(study, key).model_dump(mode="json"))
    put(ws, "limits", PaperSettings().model_dump())
    facts = build_facts(
        study.bundle, study.plan, study.snapshot, study.literature, study.lock.locked_at, MODELS
    )
    put(ws, "facts", {k: v.model_dump(mode="json") for k, v in facts.items()})
    put(ws, "years", known_years(*(ws.get(key) for key in ("plan", "snapshot", "literature"))))
    put(ws, "claims", claims_json(build_claims(study.bundle, study.plan, study.snapshot)))
    limitations = build_limitations(study.bundle, study.plan, study.snapshot, 0.8)
    put(ws, "limitations", [item.model_dump(mode="json") for item in limitations])
    references, _ = build_references(study.literature, resolve, 1)
    put(ws, "references", [r.model_dump(mode="json") for r in references])
    drawn = draw_figures(study.bundle, study.plan)
    put(ws, "figures", [f.model_dump(mode="json") for f in drawn.figures])
    put(ws, "figure_problems", drawn.problems)
    return ws
