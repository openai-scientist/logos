"""The answer of a finding places its interval against the margin on the scale of its estimate:
the locked program's margin, not the researcher's number in its own unit (a share in points is
not a log odds ratio)."""

from __future__ import annotations

from types import SimpleNamespace

from logos_execution.report.finding_md import _place, _program_margin

BUNDLE = {
    "replication_package": {
        "programs": [
            {"program": {"experiment_id": "H1-main", "sesoi": 0.1014}},
            {"program": {"experiment_id": "H1-fork-no_adjustment", "sesoi": 0.1014}},
        ]
    }
}
ANSWER = SimpleNamespace(estimate=-0.495, ci_low=-0.547, ci_high=-0.444)


def test_the_margin_is_read_from_the_locked_program():
    assert _program_margin(BUNDLE, "H1-main") == 0.1014
    assert _program_margin(BUNDLE, "H9-main") is None
    assert _program_margin({}, "H1-main") is None


def test_an_interval_beyond_the_scaled_margin_is_not_read_as_inside_it():
    on_scale = _place(ANSWER, 0.1014, "en")
    in_points = _place(ANSWER, 2.2, "en")
    assert "inside" not in on_scale
    assert on_scale != in_points  # the researcher's 2.2 points would read as inside
