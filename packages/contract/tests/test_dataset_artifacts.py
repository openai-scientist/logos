from logos_contract.artifacts import (
    DataCard,
)

SHA = "a" * 64


def _variable(name: str, position: int, **extra) -> dict:
    return {
        "name": name,
        "position": position,
        "type": "string",
        "measure": "nominal",
        "measure_source": "code",
        "summary": {"n_valid": 10, "n_missing": 2},
    } | extra


def _card(**extra) -> dict:
    return {
        "title": "Developer survey 2025",
        "n_rows": 12,
        "n_columns": 3,
        "source": {"filename": "results.zip", "format": "csv", "sha256": SHA, "member": "r.csv"},
        "variables": [
            _variable("ResponseId", 0, kind="identifier", role="none"),
            _variable(
                "JobSat",
                1,
                measure="ordinal",
                values=[
                    {"value": "1"},
                    {"value": "2", "count": 7},
                    {"value": "NA", "missing": True},
                ],
                missing_values=["NA"],
                missing_source="code",
            ),
            _variable("Language", 2, kind="multi_response", delimiter=";"),
        ],
    } | extra


def test_card_validates_and_keeps_extra_fields():
    card = DataCard.model_validate(_card(engine_note="kept"))
    assert card.dataset_id == "D1"
    assert card.variable("JobSat").values[2].missing is True
    assert card.variable("missing") is None
    assert card.model_extra["engine_note"] == "kept"
