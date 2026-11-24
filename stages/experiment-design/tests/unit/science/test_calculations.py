import json
from pathlib import Path

import pytest

from logos_experiment_design.science.power import calculate
from tests.support.calculations import q, request


@pytest.mark.parametrize(
    "case", ["independent51", "cluster20", "cluster24", "reversed20", "superiority64"]
)
def test_preserved_independent_r_reference(case):
    fixture = Path(__file__).parents[2] / "fixtures" / "power_reference.json"
    ref = json.loads(fixture.read_text())["cases"][case]
    req = request(case in {"cluster20", "cluster24", "reversed20"})
    if req.cluster:
        req.cluster.clusters_per_arm = ref["n"]
    else:
        req.n_per_arm = ref["n"]
        req.sd = q(ref["sd"])
        req.alpha = ref["alpha"]
        if case == "independent51":
            req.margin = q(0.05)
        else:
            req.contrast_type = "superiority"
            req.effect = q(0.5)
            req.sidedness = "two_sided"
    if case == "reversed20":
        req.direction = "decrease"
    result = calculate(req)
    assert result.status == "computed", result.reasons
    assert result.power == pytest.approx(ref["power"], abs=1e-8)
    assert result.df == 2 * ref["n"] - 2
    assert result.mde is None
