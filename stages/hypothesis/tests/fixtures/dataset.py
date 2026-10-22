"""A small survey data card and brief, as the dataset engine would publish them."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from logos_contract.artifacts import DATASET_BRIEF, DATASET_DATA_CARD

OBJECTIVE = "Does working remotely change job satisfaction among software employees?"


def _var(name: str, position: int, **fields: Any) -> dict[str, Any]:
    n_valid = fields.pop("n_valid", 190)
    return {
        "name": name,
        "position": position,
        "type": fields.pop("type", "numeric"),
        "measure": fields.pop("measure", "scale"),
        "measure_source": "file",
        "summary": {"n_valid": n_valid, "n_missing": 200 - n_valid},
        **fields,
    }


def card_dict() -> dict[str, Any]:
    levels = [{"value": "0", "label": "On site"}, {"value": "1", "label": "Remote"}]
    variables = [
        _var("respondent_id", 0, label="Respondent", kind="identifier", n_valid=200),
        _var("comment", 1, type="string", measure="nominal", kind="free_text", n_valid=80),
        _var("email", 2, type="string", measure="nominal", flags=["possible_pii"], n_valid=150),
        _var("satisfaction", 3, label="Job satisfaction (1-7)"),
        _var("remote", 4, label="Works remotely", measure="nominal", values=levels),
        _var("tenure", 5, label="Years at the company"),
        _var("role", 6, label="Job role", measure="nominal", type="string"),
        _var("shoe_size", 7, label="Shoe size", flags=["high_missing"], n_valid=40),
    ]
    return {
        "dataset_id": "D1",
        "title": "Remote work survey",
        "unit_of_observation": "one respondent",
        "n_rows": 200,
        "n_columns": len(variables),
        "source": {"filename": "survey.csv", "format": "csv", "sha256": "a" * 64},
        "variables": variables,
    }


def brief_dict(card_bytes: bytes, **objective: Any) -> dict[str, Any]:
    return {
        "dataset_id": "D1",
        "data_card_sha256": hashlib.sha256(card_bytes).hexdigest(),
        "objective": {
            "text": OBJECTIVE,
            "source": "proposed",
            "question_id": "Q1",
            "unmeasured": ["commute time"],
            **objective,
        },
        "questions": [
            {
                "id": "Q1",
                "text": "Do remote workers report higher satisfaction?",
                "family": "difference",
                "outcome": ["satisfaction"],
                "predictors": ["remote"],
                "covariates": ["tenure"],
                "n_complete": 180,
            }
        ],
        "domains": ["psychology"],
    }


@dataclass
class DatasetFiles:
    card: bytes
    brief: bytes

    @classmethod
    def make(cls, **objective: Any) -> DatasetFiles:
        card = json.dumps(card_dict()).encode()
        return cls(card, json.dumps(brief_dict(card, **objective)).encode())


class FakeRun:
    """The part of ``RunContext`` that ``read_dataset`` uses: ``input`` and ``settings``."""

    def __init__(self, tmp: Path, files: dict[str, bytes], block_chars: int = 24_000) -> None:
        self.settings = SimpleNamespace(dataset_block_chars=block_chars)
        self._inputs = {}
        for schema, data in files.items():
            path = tmp / schema.replace("/", "_")
            path.write_bytes(data)
            self._inputs[schema] = SimpleNamespace(path=path)

    def input(self, schema_id: str) -> Any:
        return self._inputs.get(schema_id)


def run_with(tmp: Path, files: DatasetFiles, **kw: Any) -> FakeRun:
    return FakeRun(tmp, {DATASET_BRIEF: files.brief, DATASET_DATA_CARD: files.card}, **kw)
