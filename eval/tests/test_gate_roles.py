"""The in-memory data host of the gates refuses, before unseal, the call that reads an outcome
with the exposure, as the runner does."""

from __future__ import annotations

from logos_experiment_design import covariates, releases
from logos_tables.tiers import REFUSED_BEFORE_UNSEAL

from logos_eval.gate_run import _digest, _host_answers, _workspace, dictionary_of
from logos_eval.gate_table import EXPOSURES, NUMERIC_OUTCOME, generate


def test_the_fake_host_refuses_an_outcome_read_with_the_exposure_before_unseal():
    frame, _ = generate(1, 600, null=False)
    rows = dictionary_of(frame, EXPOSURES)
    exposure = EXPOSURES[0]
    ws = _workspace(frame, rows, [(exposure, NUMERIC_OUTCOME)], _digest("roles"))
    reads_outcome = covariates.screen_args(ws, exposure, [NUMERIC_OUTCOME])
    reads_background = covariates.screen_args(ws, exposure, ["age_years"])
    with _host_answers(frame):
        _, found = releases.ask(None, ws, [reads_outcome, reads_background], op=covariates.SCREEN)  # type: ignore[arg-type]
    assert found[0] == {"error": REFUSED_BEFORE_UNSEAL}
    # positive control: the same call over a column that is not the outcome is answered
    assert "error" not in found[1] and "covariate_screen" in found[1]
