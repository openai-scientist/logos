"""How a table is encoded for a regression is pinned to the method version of the family: a change
of the encoding without a new version fails here. A new version adds its own digest."""

import hashlib
import json

import numpy as np
import pandas as pd
from logos_contract.artifacts import AnalysisFamily, Summary, ValueLabel, Variable

from logos_analysis.frame import build_analysis
from logos_analysis.registry.contract import version_of
from tests.helpers import experiment, make_card

N = 60
#: (version of linear regression, version of logistic regression) -> digest of the encoded frames.
ENCODED = {
    (2, 2): "20adb08f19923f51df3f134b975411ccefe97d56c50e2f12972cc39547ff6aac",
    (3, 3): "20adb08f19923f51df3f134b975411ccefe97d56c50e2f12972cc39547ff6aac",
    # the logistic estimate leaves out the rows of a covariate level with one outcome level; the
    # encoding of the card is the same
    (3, 4): "20adb08f19923f51df3f134b975411ccefe97d56c50e2f12972cc39547ff6aac",
    # only the slopes, not the intercept, say whether a logistic fit separates; same encoding
    (3, 5): "20adb08f19923f51df3f134b975411ccefe97d56c50e2f12972cc39547ff6aac",
    # the variance inflation of predictors that share nothing is one, not the cap; same encoding
    (4, 6): "20adb08f19923f51df3f134b975411ccefe97d56c50e2f12972cc39547ff6aac",
    # an ordinal outcome of whole numbers is read as one number; this card has none: same encoding
    (5, 6): "20adb08f19923f51df3f134b975411ccefe97d56c50e2f12972cc39547ff6aac",
    # the sensitivity checks of a linear estimate read its HC3 standard error; same encoding
    (6, 6): "20adb08f19923f51df3f134b975411ccefe97d56c50e2f12972cc39547ff6aac",
}


def _table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [round(i * 0.25, 2) for i in range(N)],
            "y": [round((i * 7 % 13) * 0.5, 2) for i in range(N)],
            "cups": [i % 5 for i in range(N)],
            "site": [("a", "b", "c")[i % 3] for i in range(N)],
            "event": [("No", "Yes")[i * 3 % 7 % 2] for i in range(N)],
        }
    )


def _card(cups_measure: str = "ordinal"):
    def column(name, position, kind, measure, values=()):
        return Variable(
            name=name,
            position=position,
            type=kind,
            measure=measure,
            measure_source="code",
            values=[ValueLabel(value=v) for v in values],
            summary=Summary(n_valid=N, n_missing=0),
        )

    variables = [
        column("x", 0, "numeric", "scale"),
        column("y", 1, "numeric", "scale"),
        column("cups", 2, "numeric", cups_measure),
        column("site", 3, "string", "nominal", ("a", "b", "c")),
        column("event", 4, "string", "nominal", ("No", "Yes")),
    ]
    return make_card("0" * 64, n_rows=N).model_copy(update={"variables": variables})


def _digest(card) -> str:
    shared = {"exposure": ["x"], "covariates": ["cups", "site"], "reference_level": None}
    rows = [
        experiment(family="linear_regression", outcome=["y"], rows="all", **shared),
        experiment(
            family="logistic_regression",
            outcome=["event"],
            event_level="Yes",
            rows="all",
            **shared,
        ),
    ]
    keep = np.ones(N, dtype=bool)
    parts = []
    for row in rows:
        analysis = build_analysis(_table(), card, row, keep, seed=1)
        parts.append(
            {
                "frame": analysis.frame.to_csv(float_format="%.10g", lineterminator="\n"),
                "dtypes": {name: str(kind) for name, kind in analysis.frame.dtypes.items()},
                "levels": analysis.levels,
            }
        )
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def test_the_encoding_of_the_regression_families_matches_their_method_version():
    versions = (
        version_of(AnalysisFamily.linear_regression),
        version_of(AnalysisFamily.logistic_regression),
    )
    assert _digest(_card()) == ENCODED.get(versions), (
        "the encoding changed or the version has no digest: raise the version in "
        "registry/contract.py and add the new digest to ENCODED"
    )


def test_the_digest_sees_a_change_of_the_encoding():
    assert _digest(_card()) != _digest(_card("nominal"))
