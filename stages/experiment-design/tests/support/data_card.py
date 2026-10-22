"""A small data card for the analysis role: one scale, one ordinal and three nominal variables."""

from logos_contract.artifacts import DataCard


def _summary(valid: int, missing: int = 0) -> dict:
    return {"n_valid": valid, "n_missing": missing}


def _levels(*pairs: tuple[str, int | None]) -> list[dict]:
    return [{"value": value, "count": count} for value, count in pairs]


def card_body() -> dict:
    return {
        "title": "Remote work survey",
        "unit_of_observation": "one respondent",
        "n_rows": 84,
        "n_columns": 5,
        "min_cell": 5,
        "source": {
            "filename": "survey.csv",
            "format": "csv",
            "sha256": "a" * 64,
            "size_bytes": 4096,
            "license": "CC-BY-4.0",
        },
        "variables": [
            {
                "name": "satisfaction",
                "position": 0,
                "type": "numeric",
                "label": "Job satisfaction",
                "measure": "scale",
                "measure_source": "code",
                "summary": _summary(80, 4),
            },
            {
                "name": "group",
                "position": 1,
                "type": "string",
                "measure": "nominal",
                "measure_source": "code",
                "values": _levels(("office", 40), ("remote", 44)),
                "summary": _summary(84),
            },
            {
                "name": "region",
                "position": 2,
                "type": "string",
                "measure": "nominal",
                "measure_source": "code",
                "values": _levels(("north", 30), ("south", 30), ("east", 24)),
                "summary": _summary(84),
            },
            {
                "name": "rank",
                "position": 3,
                "type": "string",
                "measure": "ordinal",
                "measure_source": "code",
                "values": _levels(("low", 20), ("mid", 40), ("high", 24)),
                "summary": _summary(84),
            },
            {
                "name": "contract",
                "position": 4,
                "type": "string",
                "measure": "nominal",
                "measure_source": "code",
                "values": _levels(("permanent", 70), ("fixed", 11), ("casual", None)),
                "missing_values": ["NA"],
                "summary": _summary(81, 3),
            },
        ],
        "access": [
            {"actor": "code", "what": "univariate profile", "rows": "all"},
            {"actor": "llm", "what": "variable descriptions", "rows": "none"},
        ],
        "split": {
            "seed": 7,
            "exploration_fraction": 0.5,
            "n_exploration": 42,
            "n_confirmation": 42,
        },
    }


def make_card(**overrides) -> DataCard:
    return DataCard.model_validate(card_body() | overrides)
