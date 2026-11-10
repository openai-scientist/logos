"""A fallback must name another family, and a not_converged fallback is demanded only when code
finds another family that fits."""

from logos_engine.harness import Actor

from logos_experiment_design import programs

ROW = {"family": "logistic_regression", "outcome": ["JobSat"], "exposure": ["RemoteWork"]}


def _only(ws, *families):
    ws.put("families", {**ws.get("families"), "H1": list(families)}, Actor.code)


def test_a_fallback_to_the_programs_own_family_is_refused(fresh):
    _, ws = fresh
    same = {**ROW, "fallbacks": [{"when": "not_converged", "use": "logistic_regression"}]}
    assert any("own family" in p for p in programs.problems(ws, "H1", same))
    other = {**ROW, "fallbacks": [{"when": "not_converged", "use": "chi_square"}]}
    assert not any("own family" in p for p in programs.problems(ws, "H1", other))


def test_a_logistic_program_on_repeated_units_with_no_other_family_is_valid_without_a_fallback(
    fresh,
):
    _, ws = fresh
    _only(ws, "logistic_regression", "chi_square")
    # positive control: on independent rows chi_square is another family, so it is demanded
    assert any("not_converged fallback" in p for p in programs.problems(ws, "H1", ROW))
    ws.put("split", {**ws.get("split"), "analysis_unit": "subject"}, Actor.code)
    assert not any("fallback" in p for p in programs.problems(ws, "H1", ROW))


def test_the_message_names_the_families_a_fallback_can_use(fresh):
    _, ws = fresh
    _only(ws, "logistic_regression", "chi_square", "fisher_exact")
    (found,) = [p for p in programs.problems(ws, "H1", ROW) if "not_converged" in p]
    assert "chi_square, fisher_exact" in found
