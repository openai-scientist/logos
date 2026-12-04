"""The independent recomputation script, on a synthetic table built here with a hand-made plan and
bundle in the shapes of the real objects. The published values are computed in this file by routes
other than the script's own: closed-form numpy, scipy tests, a GLM, pairwise comparison."""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.api import GLM
from statsmodels.genmod.families import Binomial
from statsmodels.stats.proportion import confint_proportions_2indep

SCRIPT = Path(__file__).resolve().parents[1] / "recompute" / "recompute.py"
CORE = Path(__file__).resolve().parents[2] / "packages/recompute/src/logos_recompute/core.py"
_spec = importlib.util.spec_from_file_location("recompute_under_test", SCRIPT)
assert _spec is not None and _spec.loader is not None
recompute = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(recompute)

N_ROWS = 3000
MIN_CELL = 5
GROUPS = ["Remote", "In-person"]


# -- the synthetic world ------------------------------------------------------------------------


def make_table() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    group = rng.choice(["Remote", "In-person", "Hybrid"], N_ROWS, p=[0.4, 0.4, 0.2])
    employed = rng.choice(["Employed", "Student"], N_ROWS, p=[0.9, 0.1])
    experience = rng.integers(0, 40, N_ROWS).astype(float)
    satisfaction = np.clip(
        np.round(6 + 0.8 * (group == "Remote") + 0.03 * experience + rng.normal(0, 2, N_ROWS)),
        0,
        10,
    )
    pay = np.exp(10 + 0.2 * (group == "Remote") + 0.01 * experience + rng.normal(0, 0.5, N_ROWS))
    size = rng.choice(["S", "M", "L"], N_ROWS, p=[0.5, 0.3, 0.2]).astype(object)
    chance = 0.3 + 0.2 * (group == "Remote")
    flag = np.where(rng.random(N_ROWS) < chance, "Yes", "No")
    frame = pd.DataFrame(
        {
            "Id": np.arange(N_ROWS).astype(str),
            "Group": group,
            "Emp": employed,
            "Sat": satisfaction.astype(int).astype(str),
            "Exp": experience.astype(int).astype(str),
            "Pay": np.round(pay, 2).astype(str),
            "Size": size,
            "Flag": flag,
        }
    )
    eligible = np.flatnonzero((frame.Group != "Hybrid") & (frame.Emp == "Employed"))
    for k, row in enumerate(eligible[:20]):  # ten levels of two rows each: all below the cell floor
        frame.loc[row, "Size"] = f"X{k // 2}"
    frame.loc[eligible[30:60], "Sat"] = "NA"
    frame.loc[eligible[60:90], "Exp"] = ""
    frame.loc[eligible[90:120], "Size"] = ""
    return frame


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode()


def release_args() -> dict[str, Any]:
    kinds = {
        "Group": "categorical",
        "Emp": "categorical",
        "Sat": "numeric",
        "Exp": "numeric",
        "Pay": "numeric",
        "Size": "categorical",
        "Flag": "categorical",
    }
    return {
        "columns": [{"name": n, "kind": k, "levels": [], "missing": []} for n, k in kinds.items()],
        "max_levels": 30,
        "min_cell": MIN_CELL,
        "population": population(),
        "related": [],
    }


def population() -> list[dict[str, Any]]:
    return [
        {"variable": "Group", "levels": GROUPS, "min": None, "max": None},
        {"variable": "Emp", "levels": ["Employed"], "min": None, "max": None},
    ]


def program(eid: str, family: str, outcome: str, exposure: str, **extra: Any) -> dict[str, Any]:
    base = {
        "alpha": 0.05,
        "controls": [],
        "covariates": [],
        "datasets": ["primary"],
        "event_level": None,
        "experiment_id": eid,
        "exposure": [exposure],
        "fallbacks": [],
        "family": family,
        "hypothesis_ids": [eid.split("-")[0]],
        "missing_data": "complete_case",
        "outcome": [outcome],
        "population": population(),
        "reference_level": "In-person",
        "role": "primary",
        "rows": "confirmation",
        "transforms": [],
        "type": "analysis",
    }
    return {**base, **extra}


PROGRAMS = [
    program(
        "H1-main",
        "linear_regression",
        "Sat_score",
        "Group",
        covariates=["Exp", "Size"],
        transforms=[
            {"into": "Sat_score", "kind": "scale_mean", "levels": [], "variables": ["Sat"]}
        ],
    ),
    program(
        "H2-main",
        "linear_regression",
        "Pay",
        "Group",
        covariates=["Exp"],
        transforms=[{"into": None, "kind": "log", "levels": [], "variables": ["Pay"]}],
    ),
    program("H3-main", "mean_difference", "Sat", "Group"),
    program(
        "H4-main", "logistic_regression", "Flag", "Group", covariates=["Exp"], event_level="Yes"
    ),
    program("H5-main", "two_proportion", "Flag", "Group", event_level="Yes"),
    program("H6-main", "pearson", "Sat", "Exp"),
    program("H7-main", "spearman", "Sat", "Exp"),
    program("H8-main", "rank_difference", "Sat", "Group"),
]


def split_draw(sha: str) -> np.ndarray:
    return np.random.default_rng([int(sha[:8], 16), 1]).random(N_ROWS) < 0.2


# -- expected values by other routes -------------------------------------------------------------


def numbers(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def collapsed_size(size: pd.Series) -> pd.Series:
    """Size with the levels held by fewer rows than the floor (over the population) joined."""
    counts = size.value_counts()
    rare = set(counts[counts < MIN_CELL].index)
    return size.map(lambda s: "rare" if s in rare else s)


def analysed(table: pd.DataFrame, confirmation: np.ndarray) -> pd.DataFrame:
    """Every column read as numbers or text, restricted to the population and the part."""
    everyone = table[table.Group.isin(GROUPS) & (table.Emp == "Employed")].copy()
    size = collapsed_size(everyone.Size.replace("", np.nan).dropna())
    everyone["Size2"] = size
    frame = everyone[confirmation[everyone.index.to_numpy()]].copy()
    frame["Sat"], frame["Exp"], frame["Pay"] = (numbers(frame[c]) for c in ("Sat", "Exp", "Pay"))
    return frame


def estimate(
    metric: str,
    value: float,
    ci: tuple[float, float],
    ci90: tuple[float, float],
    p: float,
    n: int,
    df: int | None,
    min_cell: int | None,
) -> dict[str, Any]:
    keep = lambda v: float(f"{v:.10g}")  # noqa: E731 - the bundle keeps ten significant digits
    return {
        "metric": metric,
        "value": keep(value),
        "ci_low": keep(ci[0]),
        "ci_high": keep(ci[1]),
        "ci90_low": keep(ci90[0]),
        "ci90_high": keep(ci90[1]),
        "p_value": keep(p),
        "n_used": n,
        "residual_df": df,
        "min_cell": min_cell,
    }


def wald(metric, value, se, p, n, df, min_cell, quantile) -> dict[str, Any]:
    return estimate(
        metric,
        value,
        (value - quantile(0.975) * se, value + quantile(0.975) * se),
        (value - quantile(0.95) * se, value + quantile(0.95) * se),
        p,
        n,
        df,
        min_cell,
    )


def expected_linear(frame, outcome, covariates, unit=None) -> dict[str, Any]:
    """The coefficient of the group with HC3 standard errors, or with ``unit`` (a column) the
    standard errors clustered by it: the CR1 factor G / (G - 1) * (n - 1) / (n - k) and a t
    reference on G - 1 degrees of freedom."""
    d = frame.dropna(subset=[outcome, *covariates]).copy()
    y = d[outcome].to_numpy(float)
    columns = [np.ones(len(d)), (d.Group == "Remote").to_numpy(float)]
    for name in covariates:
        if name == "Size2":
            levels = sorted(d.Size2.unique())[1:]
            columns += [(d.Size2 == level).to_numpy(float) for level in levels]
        else:
            columns.append(d[name].to_numpy(float))
    x = np.column_stack(columns)
    inverse = np.linalg.inv(x.T @ x)
    beta = inverse @ x.T @ y
    resid = y - x @ beta
    leverage = np.einsum("ij,jk,ik->i", x, inverse, x)
    scaled = x * (resid / (1 - leverage))[:, None]
    df = len(y) - x.shape[1]
    if unit is None:
        cov = inverse @ (scaled.T @ scaled) @ inverse
    else:
        sums = pd.DataFrame(x * resid[:, None]).groupby(d[unit].to_numpy()).sum().to_numpy()
        g, k = len(sums), x.shape[1]
        cov = inverse @ (sums.T @ sums) @ inverse * (g / (g - 1) * (len(y) - 1) / (len(y) - k))
        df = g - 1
    se = float(np.sqrt(cov[1, 1]))
    p = 2 * stats.t.sf(abs(beta[1] / se), df)
    return wald(
        "linear_coefficient",
        float(beta[1]),
        se,
        p,
        len(y),
        df,
        int(d.Group.value_counts().min()),
        lambda q: stats.t.ppf(q, df),
    )


def expected_h1(frame):
    return expected_linear(frame, "Sat", ["Exp", "Size2"])


def expected_h2(frame):
    d = frame[frame.Pay > 0].copy()
    d["LogPay"] = np.log(d.Pay)
    return expected_linear(d, "LogPay", ["Exp"])


def expected_h3(frame):
    d = frame.dropna(subset=["Sat"])
    a, b = d.Sat[d.Group == "Remote"].to_numpy(float), d.Sat[d.Group == "In-person"].to_numpy(float)
    test = stats.ttest_ind(a, b, equal_var=False)
    ci, ci90 = test.confidence_interval(0.95), test.confidence_interval(0.90)
    return estimate(
        "mean_difference",
        float(a.mean() - b.mean()),
        (ci.low, ci.high),
        (ci90.low, ci90.high),
        float(test.pvalue),
        len(a) + len(b),
        None,
        min(len(a), len(b)),
    )


def expected_h4(frame):
    d = frame.dropna(subset=["Exp"])
    x = np.column_stack(
        [np.ones(len(d)), (d.Group == "Remote").to_numpy(float), d.Exp.to_numpy(float)]
    )
    y = (d.Flag == "Yes").to_numpy(float)
    fit = GLM(y, x, family=Binomial()).fit()
    table = pd.crosstab(d.Group, d.Flag).to_numpy()
    return wald(
        "log_odds_ratio",
        float(fit.params[1]),
        float(fit.bse[1]),
        float(fit.pvalues[1]),
        len(d),
        None,
        int(table.min()),
        stats.norm.ppf,
    )


def expected_h5(frame):
    on, off = frame[frame.Group == "Remote"], frame[frame.Group == "In-person"]
    x1, n1, x2, n2 = (on.Flag == "Yes").sum(), len(on), (off.Flag == "Yes").sum(), len(off)
    ci = confint_proportions_2indep(x1, n1, x2, n2, method="newcomb", compare="diff", alpha=0.05)
    ci90 = confint_proportions_2indep(x1, n1, x2, n2, method="newcomb", compare="diff", alpha=0.10)
    pooled = (x1 + x2) / (n1 + n2)
    z = (x1 / n1 - x2 / n2) / np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    return estimate(
        "difference_of_proportions",
        x1 / n1 - x2 / n2,
        ci,
        ci90,
        float(2 * stats.norm.sf(abs(z))),
        n1 + n2,
        None,
        int(min(x1, n1 - x1, x2, n2 - x2)),
    )


def fisher(r: float, n: int) -> tuple[tuple[float, float], tuple[float, float]]:
    def limits(q):
        half = stats.norm.ppf(q) / np.sqrt(n - 3)
        return float(np.tanh(np.arctanh(r) - half)), float(np.tanh(np.arctanh(r) + half))

    return limits(0.975), limits(0.95)


def correlation(frame, metric, r) -> dict[str, Any]:
    n = len(frame)
    p = 2 * stats.t.sf(abs(r) * np.sqrt((n - 2) / (1 - r**2)), n - 2)
    ci, ci90 = fisher(r, n)
    return estimate(metric, r, ci, ci90, float(p), n, n - 2, None)


def expected_h6(frame):
    d = frame.dropna(subset=["Sat", "Exp"])
    return correlation(d, "pearson_r", float(np.corrcoef(d.Sat, d.Exp)[0, 1]))


def expected_h7(frame):
    d = frame.dropna(subset=["Sat", "Exp"])
    return correlation(d, "spearman_rho", float(np.corrcoef(d.Sat.rank(), d.Exp.rank())[0, 1]))


def expected_h8(frame):
    d = frame.dropna(subset=["Sat"])
    a, b = d.Sat[d.Group == "Remote"].to_numpy(float), d.Sat[d.Group == "In-person"].to_numpy(float)
    wins = (a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])
    a12 = float(wins.mean())
    n1, n2 = len(a), len(b)
    q1, q2 = a12 / (2 - a12), 2 * a12**2 / (1 + a12)
    se = np.sqrt(
        (a12 * (1 - a12) + (n1 - 1) * (q1 - a12**2) + (n2 - 1) * (q2 - a12**2)) / (n1 * n2)
    )
    value = a12 - 0.5
    ci = (value - stats.norm.ppf(0.975) * se, value + stats.norm.ppf(0.975) * se)
    ci90 = (value - stats.norm.ppf(0.95) * se, value + stats.norm.ppf(0.95) * se)
    p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
    return estimate("a12_minus_half", value, ci, ci90, float(p), n1 + n2, None, min(n1, n2))


EXPECTED = [
    expected_h1,
    expected_h2,
    expected_h3,
    expected_h4,
    expected_h5,
    expected_h6,
    expected_h7,
    expected_h8,
]


# -- the objects ---------------------------------------------------------------------------------


def make_world() -> dict[str, Any]:
    table = make_table()
    raw = csv_bytes(table)
    sha = hashlib.sha256(raw).hexdigest()
    draw = split_draw(sha)
    labels = np.where(draw, 2, 1).astype(np.int8)
    frame = analysed(table, ~draw)
    records, hypotheses, diagnosis = [], [], {}
    for prog, expect in zip(PROGRAMS, EXPECTED, strict=True):
        hid = prog["hypothesis_ids"][0]
        found = expect(frame)
        records.append(
            {
                "experiment_id": prog["experiment_id"],
                "hypothesis_id": hid,
                "kind": "main",
                "estimate": found,
                "n_used": found["n_used"],
                "fallback": None,
                "not_computed": None,
            }
        )
        hypotheses.append({"id": hid, "program": prog})
        diagnosis[hid] = {"twin": {"releases": [f"release-{hid}"]}}
    releases = [{"id": f"release-{h}", "args": release_args()} for h in diagnosis]
    return {
        "raw": raw,
        "snapshot": {
            "sources": [{"id": "primary", "role": "primary", "sha256": sha, "rows": N_ROWS}],
            "source_roles": {"primary": "primary"},
            "cleaning_recipe": {"steps": []},
            "data_checks": [],
            "split": {
                "fractions": {"confirmation": 0.8, "reserve": 0.2},
                "parts": {
                    "confirmation": int((labels == 1).sum()),
                    "reserve": int((labels == 2).sum()),
                    "exploration": 0,
                },
            },
        },
        "plan": {
            "hypotheses": hypotheses,
            "robustness": {},
            "design_diagnosis": {"hypotheses": diagnosis, "releases": releases},
        },
        "lock": {"split_digest": hashlib.sha256(labels.tobytes()).hexdigest()},
        "bundle": {"confirmatory_results": records},
    }


@pytest.fixture(scope="module")
def world() -> dict[str, Any]:
    return make_world()


def execute(tmp_path: Path, world: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    paths = {}
    for name in ("snapshot", "plan", "lock", "bundle"):
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(world[name]), encoding="utf-8")
    csv = tmp_path / "table.csv"
    csv.write_bytes(world["raw"])
    out = tmp_path / "report.json"
    code = recompute.main(
        [
            "--csv",
            str(csv),
            "--snapshot",
            str(paths["snapshot"]),
            "--plan",
            str(paths["plan"]),
            "--lock",
            str(paths["lock"]),
            "--bundle",
            str(paths["bundle"]),
            "--out",
            str(out),
        ]
    )
    return code, json.loads(out.read_text(encoding="utf-8"))


def status_of(report: dict[str, Any], experiment_id: str) -> str:
    return next(p["status"] for p in report["programs"] if p["experiment_id"] == experiment_id)


def record_of(world: dict[str, Any], experiment_id: str) -> dict[str, Any]:
    return next(
        r for r in world["bundle"]["confirmatory_results"] if r["experiment_id"] == experiment_id
    )


# -- behaviour -----------------------------------------------------------------------------------


def test_every_program_matches(tmp_path, world):
    code, report = execute(tmp_path, world)
    assert [p["status"] for p in report["programs"]] == ["match"] * len(PROGRAMS)
    assert all(c["status"] == "match" for c in report["checks"])
    assert {c["name"] for c in report["checks"]} >= {"file_sha256", "split_digest"}
    assert report["ok"] is True and code == 0


def test_the_rare_level_group_changes_the_published_value(tmp_path, world):
    """Positive control: a published value built with the rare levels placed in another level does
    not match, so the merge of rare levels is part of what the script reproduces."""
    table = make_table()
    raw_sha = world["snapshot"]["sources"][0]["sha256"]
    frame = analysed(table, ~split_draw(raw_sha))
    frame["Size2"] = (
        frame["Size"]
        .replace("", np.nan)
        .map(lambda s: "S" if isinstance(s, str) and s.startswith("X") else s)
    )
    without = expected_linear(frame, "Sat", ["Exp", "Size2"])
    changed = copy.deepcopy(world)
    record_of(changed, "H1-main")["estimate"] = without
    _, report = execute(tmp_path, changed)
    assert status_of(report, "H1-main") == "mismatch"


@pytest.mark.parametrize("field", ["value", "ci_low", "p_value"])
def test_a_changed_number_is_a_mismatch(tmp_path, world, field):
    changed = copy.deepcopy(world)
    record_of(changed, "H1-main")["estimate"][field] *= 1.01
    code, report = execute(tmp_path, changed)
    assert status_of(report, "H1-main") == "mismatch"
    assert status_of(report, "H2-main") == "match"
    bad = next(
        f
        for p in report["programs"]
        if p["experiment_id"] == "H1-main"
        for f in p["fields"]
        if f["status"] == "mismatch"
    )
    assert bad["field"] == field and bad["published"] != bad["recomputed"]
    assert code == 1 and report["ok"] is False


def test_a_changed_row_count_is_a_mismatch(tmp_path, world):
    changed = copy.deepcopy(world)
    record = record_of(changed, "H3-main")
    record["n_used"] += 1
    record["estimate"]["n_used"] += 1
    code, report = execute(tmp_path, changed)
    assert status_of(report, "H3-main") == "mismatch"
    assert code == 1


def _pipeline_n_used(world: dict[str, Any], prog: dict[str, Any], tmp_path: Path) -> int:
    """The rows the execution stage's confirmation computation uses for ``prog``: the table read
    as the stage reads it, the split it draws, the twin card of the plan's release."""
    from types import SimpleNamespace

    from logos_analysis.twin import twin_card
    from logos_contract.artifacts import IndexedExperiment
    from logos_execution.data.results import program_result
    from logos_execution.data.tables import load_primary, part_rows
    from logos_tables.relations import relations
    from logos_tables.split import split_labels

    csv = tmp_path / "table.csv"
    csv.write_bytes(world["raw"])
    no_recipe = SimpleNamespace(
        cleaning_recipe=world["snapshot"]["cleaning_recipe"], data_checks=[]
    )
    frame = load_primary(csv, "table.csv", no_recipe)
    sha = world["snapshot"]["sources"][0]["sha256"]
    labels = split_labels(len(frame), sha, world["snapshot"]["split"]["fractions"], None, frame)
    measures = {"Sat": "scale", "Exp": "scale", "Pay": "scale"}
    dictionary = [{"column": c, "measure": measures.get(c, "nominal")} for c in frame.columns]
    card = twin_card(relations(frame, release_args()), dictionary, MIN_CELL)
    indexed = IndexedExperiment.model_validate(
        {**prog, "baselines": [], "metrics": [], "plan_section": "main"}
    )
    result = program_result(indexed, card, frame, part_rows(labels, "confirmation"), 1, 19)
    assert result["not_computed"] is None
    return int(result["n_used"])


def _recomputed_n_used(report: dict[str, Any], experiment_id: str) -> int:
    entry = next(p for p in report["programs"] if p["experiment_id"] == experiment_id)
    return next(f["recomputed"] for f in entry["fields"] if f["field"] == "n_used")


def test_a_levels_filter_on_another_column_reaches_both_computations_with_the_same_rows(
    tmp_path, world
):
    """The population of H3 names Emp (a column that is neither its exposure nor its outcome) at
    one level. The execution stage and the second path keep the same rows under that filter."""
    prog = next(p for p in PROGRAMS if p["experiment_id"] == "H3-main")
    assert {"variable": "Emp", "levels": ["Employed"], "min": None, "max": None} in prog[
        "population"
    ]
    (tmp_path / "pipeline").mkdir()
    filtered = _pipeline_n_used(world, prog, tmp_path / "pipeline")
    _, report = execute(tmp_path, world)
    assert status_of(report, "H3-main") == "match"
    assert (
        filtered == _recomputed_n_used(report, "H3-main") == record_of(world, "H3-main")["n_used"]
    )
    # Positive control: without the Emp filter both paths keep the students too, alike, and the
    # published count of the filtered program no longer matches.
    wide = copy.deepcopy(world)
    hypothesis = next(h for h in wide["plan"]["hypotheses"] if h["id"] == "H3")
    hypothesis["program"]["population"] = [
        r for r in hypothesis["program"]["population"] if r["variable"] != "Emp"
    ]
    (tmp_path / "wide").mkdir()
    (tmp_path / "wide" / "pipeline").mkdir()
    unfiltered = _pipeline_n_used(wide, hypothesis["program"], tmp_path / "wide" / "pipeline")
    _, wide_report = execute(tmp_path / "wide", wide)
    assert unfiltered > filtered
    assert _recomputed_n_used(wide_report, "H3-main") == unfiltered
    assert status_of(wide_report, "H3-main") == "mismatch"


def expected_with_site(frame):
    """A logistic fit adjusted for Site, on the rows of the sites that hold both outcome levels."""
    d = frame.dropna(subset=["Exp"])
    d = d[d.Site != "Z"]
    x = np.column_stack(
        [
            np.ones(len(d)),
            (d.Group == "Remote").to_numpy(float),
            d.Exp.to_numpy(float),
            (d.Site == "B").to_numpy(float),
        ]
    )
    y = (d.Flag == "Yes").to_numpy(float)
    fit = GLM(y, x, family=Binomial()).fit()
    table = pd.crosstab(d.Group, d.Flag).to_numpy()
    return wald(
        "log_odds_ratio",
        float(fit.params[1]),
        float(fit.bse[1]),
        float(fit.pvalues[1]),
        len(d),
        None,
        int(table.min()),
        stats.norm.ppf,
    )


def test_a_fit_that_leaves_out_a_separating_site_is_counted_by_the_rows_it_used(
    tmp_path, monkeypatch
):
    """A site of forty rows that all hold one outcome level has no finite coefficient, so a
    logistic fit that adjusts for Site leaves its rows out; the record counts the rows the fit
    used, and the script counts them by its own fit."""
    table = make_table()
    eligible = np.flatnonzero((table.Group != "Hybrid") & (table.Emp == "Employed"))
    table["Site"] = np.where(np.arange(N_ROWS) % 2 == 0, "A", "B")
    table.loc[eligible[200:240], ["Site", "Flag"]] = ["Z", "No"]
    here = sys.modules[__name__]
    plain_args = release_args()
    site = {"name": "Site", "kind": "categorical", "levels": [], "missing": []}
    monkeypatch.setattr(here, "make_table", lambda: table)
    monkeypatch.setattr(
        here, "release_args", lambda: {**plain_args, "columns": [*plain_args["columns"], site]}
    )
    with_site = program(
        "H9-main",
        "logistic_regression",
        "Flag",
        "Group",
        covariates=["Exp", "Site"],
        event_level="Yes",
    )
    monkeypatch.setattr(here, "PROGRAMS", [*PROGRAMS, with_site])
    monkeypatch.setattr(here, "EXPECTED", [*EXPECTED, expected_with_site])
    world = make_world()
    frame = analysed(table, ~split_draw(world["snapshot"]["sources"][0]["sha256"]))
    complete = frame.dropna(subset=["Exp"])
    left_out = int((complete.Site == "Z").sum())
    record = record_of(world, "H9-main")
    assert left_out > MIN_CELL and record["n_used"] == len(complete) - left_out
    assert set(complete[complete.Site == "Z"].Flag) == {"No"}, "the site holds one outcome level"
    _, report = execute(tmp_path, world)
    assert [p["status"] for p in report["programs"]] == ["match"] * 9
    # positive control: a record that counts every complete row is a mismatch
    record["n_used"] = len(complete)
    (tmp_path / "every").mkdir()
    _, report = execute(tmp_path / "every", world)
    assert status_of(report, "H9-main") == "mismatch"


def test_a_wrong_sign_is_a_mismatch(tmp_path, world):
    changed = copy.deepcopy(world)
    estimate_ = record_of(changed, "H4-main")["estimate"]
    estimate_["value"] = -estimate_["value"]
    estimate_["ci_low"], estimate_["ci_high"] = -estimate_["ci_high"], -estimate_["ci_low"]
    code, report = execute(tmp_path, changed)
    assert status_of(report, "H4-main") == "mismatch"
    assert code == 1


def test_an_unknown_family_is_unproven_and_never_a_match(tmp_path, world):
    changed = copy.deepcopy(world)
    changed["plan"]["hypotheses"][0]["program"]["family"] = "ordinal_regression"
    code, report = execute(tmp_path, changed)
    first = report["programs"][0]
    assert first["status"] == "unproven" and "ordinal_regression" in first["reason"]
    assert report["summary"]["unproven"] == 1 and report["ok"] is False
    assert code == 1


def test_a_missing_published_result_is_unproven(tmp_path, world):
    changed = copy.deepcopy(world)
    changed["bundle"]["confirmatory_results"] = [
        r for r in changed["bundle"]["confirmatory_results"] if r["experiment_id"] != "H5-main"
    ]
    code, report = execute(tmp_path, changed)
    assert status_of(report, "H5-main") == "unproven" and code == 1


def test_a_plan_without_a_release_leaves_categorical_programs_unproven(tmp_path, world):
    changed = copy.deepcopy(world)
    changed["plan"]["design_diagnosis"]["releases"] = []
    code, report = execute(tmp_path, changed)
    assert status_of(report, "H1-main") == "unproven"
    assert any("release" in p.get("reason", "") for p in report["programs"])
    assert code == 1


def test_a_release_with_rows_reads_only_the_named_parts():
    """A level held only by confirmation rows is shown by a release of every row and hidden by a
    release that names the reserve part."""
    sha = "ab" * 32
    fractions = {"confirmation": 0.8, "reserve": 0.2}
    labels = recompute.part_labels(2000, sha, fractions)
    column = np.full(2000, "A", dtype=object)
    column[np.flatnonzero(labels == recompute.CONFIRMATION)[:20]] = "B"
    frame = pd.DataFrame({"Col": column})
    args = {
        "columns": [{"name": "Col", "kind": "categorical", "levels": [], "missing": []}],
        "max_levels": 30,
        "min_cell": MIN_CELL,
        "population": [],
        "related": [],
    }
    rows = {"seed_sha256": sha, "fractions": fractions, "parts": ["reserve"]}
    assert recompute.Release(frame, args).shown["Col"] == ["A", "B"]  # positive control
    only_reserve = recompute.Release(frame, {**args, "rows": rows})
    assert only_reserve.shown["Col"] == ["A"] and only_reserve.merged["Col"] is False
    assert (labels == recompute.RESERVE).sum() > 0


def test_a_coded_ordinal_column_is_a_category_and_a_scale_one_stays_a_number():
    frame = pd.DataFrame({"year": ["1", "2", "3", "4"] * 10, "grade": ["1.5", "2", "3", "4"] * 10})
    args = {
        "columns": [{"name": "year", "kind": "numeric"}, {"name": "grade", "kind": "numeric"}],
        "min_cell": 5,
        "max_levels": 30,
    }
    measures = {"year": "ordinal", "grade": "ordinal"}
    release = recompute.Release(frame, args, measures)
    assert release.kind == {"year": "categorical", "grade": "numeric"}
    assert sorted(release.column(frame, "year").unique()) == ["1", "2", "3", "4"]
    as_scale = recompute.Release(frame, args, {"year": "scale"})
    assert as_scale.kind["year"] == "numeric"


def test_the_duplicate_step_drops_full_row_repeats_and_keeps_a_repeated_id_with_other_values():
    frame = pd.DataFrame({"id": ["1", "1", "2", "2"], "v": ["a", "a", "b", "c"]})
    recipe = {"steps": [{"kind": "drop_duplicate_rows", "column": "id", "cites": "duplicate_rows"}]}
    out = recompute.clean(frame, recipe, [])
    assert out["v"].tolist() == ["a", "b", "c"]


def _levels_rule_after_tidying(allowed: str) -> tuple[pd.DataFrame, dict, list]:
    frame = pd.DataFrame({"job": ["Full  time", "Part time", "Other"]})
    steps = [
        {"kind": "normalise_text", "column": "job"},
        {"kind": "set_invalid_missing", "column": "job", "check_id": "jobs"},
    ]
    check = {"id": "jobs", "kind": "levels", "params": {"allowed": [allowed, "Part time"]}}
    return frame, {"steps": steps}, [check]


def test_a_levels_rule_after_a_tidying_step_reads_its_levels_as_the_tidied_cells():
    out = recompute.clean(*_levels_rule_after_tidying("Full  time"))
    assert out["job"].iloc[:2].tolist() == ["Full time", "Part time"]
    assert pd.isna(out["job"].iloc[2])  # positive control: a level outside the rule still goes


def test_a_levels_rule_with_no_tidying_step_reads_its_levels_as_written():
    frame, recipe, checks = _levels_rule_after_tidying("Full  time")
    out = recompute.clean(frame, {"steps": recipe["steps"][1:]}, checks)
    assert out["job"].iloc[0] == "Full  time" and pd.isna(out["job"].iloc[2])  # the rule's spelling


def test_a_changed_split_digest_fails_the_check(tmp_path, world):
    changed = copy.deepcopy(world)
    changed["lock"]["split_digest"] = "0" * 64
    code, report = execute(tmp_path, changed)
    check = next(c for c in report["checks"] if c["name"] == "split_digest")
    assert check["status"] == "mismatch" and code == 1


def test_a_changed_file_fails_the_digest_check(tmp_path, world):
    changed = copy.deepcopy(world)
    changed["raw"] = world["raw"] + b"999999,Remote,Employed,5,5,5.0,S,Yes\n"
    code, report = execute(tmp_path, changed)
    check = next(c for c in report["checks"] if c["name"] == "file_sha256")
    assert check["status"] == "mismatch" and code == 1


def test_the_report_names_what_the_objects_did_not_state(tmp_path, world):
    _, report = execute(tmp_path, world)
    text = " ".join(report["findings"])
    assert "no answer" in text and "HC3" in text and "release" in text


def leaks(report_text: str, values: list[str]) -> list[str]:
    return [v for v in values if v in report_text]


def test_the_report_holds_no_row_and_no_cell(tmp_path, world):
    _, report = execute(tmp_path, world)
    text = json.dumps(report)
    table = make_table()
    labels = ["Remote", "In-person", "Employed", "Student", "X3"]
    assert set(labels) <= set(table.to_numpy().ravel()), "the labels must be cells of the table"
    # positive control: the matcher finds a label when one is present
    assert leaks(text + " Remote", labels) == ["Remote"]
    assert leaks(text, labels) == []


def test_the_script_imports_nothing_from_logos():
    tree = ast.parse(CORE.read_text(encoding="utf-8"))
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
        elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "__import__":
            imported += [a.value for a in node.args if isinstance(a, ast.Constant)]
    assert imported, "the parser found no import: the check would pass on any file"
    assert not [name for name in imported if "logos" in name.split(".")[0].lower()]
    assert {name.split(".")[0] for name in imported} <= {
        "__future__",
        "argparse",
        "hashlib",
        "json",
        "math",
        "sys",
        "warnings",
        "collections",
        "pathlib",
        "typing",
        "numpy",
        "pandas",
        "scipy",
        "statsmodels",
    }


def _units_by_hand(table: pd.DataFrame, column: str) -> np.ndarray:
    """The unit of each row: the distinct non-empty cells numbered in sorted order, an empty cell a
    unit of its own after them."""
    cells = table[column].astype(str).str.strip()
    names = sorted(set(cells[cells != ""]))
    ids = cells.map({name: i for i, name in enumerate(names)})
    empty = np.flatnonzero((cells == "").to_numpy())
    ids.iloc[empty] = len(names) + np.arange(len(empty))
    return ids.to_numpy(dtype=int)


def test_a_split_by_unit_is_recomputed_from_the_unit_column(tmp_path, world):
    table = make_table()
    sha = hashlib.sha256(world["raw"]).hexdigest()
    ids = _units_by_hand(table, "Size")
    draws = np.random.default_rng(int(sha[:8], 16)).random(ids.max() + 1)
    again = np.random.default_rng([int(sha[:8], 16), 1]).random(ids.max() + 1)
    per_unit = np.where(again < 0.2, 2, 1).astype(np.int8)
    labels = per_unit[ids]
    assert (table["Size"] == "").any() and draws.size < N_ROWS  # empty cells and repeated units
    changed = copy.deepcopy(world)
    changed["snapshot"]["split"] |= {"method": "by_unit", "unit_column": "Size"}
    changed["snapshot"]["split"]["parts"] = {
        "confirmation": int((labels == 1).sum()),
        "reserve": int((labels == 2).sum()),
        "exploration": 0,
    }
    changed["lock"]["split_digest"] = hashlib.sha256(labels.tobytes()).hexdigest()
    _, report = execute(tmp_path, changed)
    checks = {c["name"]: c["status"] for c in report["checks"]}
    assert checks["split_digest"] == "match" and checks["rows_in_reserve"] == "match"
    assert checks["rows_in_confirmation"] == "match"
    # positive control: the lock of the split by row no longer matches
    (tmp_path / "stale").mkdir()
    stale = copy.deepcopy(changed)
    stale["lock"]["split_digest"] = world["lock"]["split_digest"]
    assert any(
        c["name"] == "split_digest" and c["status"] == "mismatch"
        for c in execute(tmp_path / "stale", stale)[1]["checks"]
    )


def test_the_script_and_the_pipeline_draw_a_split_by_unit_alike():
    from logos_tables.split import split_labels

    cells = ["b", "a", " b ", "7.0", "7", "", None, float("nan"), "c", "a"] * 40
    units = pd.Series(cells, dtype=object)
    fractions = {"exploration": 0.3, "confirmation": 0.5, "reserve": 0.2}
    sha = "cd" * 32
    mine = recompute.part_labels(len(units), sha, fractions, units)
    theirs = split_labels(len(units), sha, fractions, units)
    assert np.array_equal(mine, theirs)
    assert not np.array_equal(mine, recompute.part_labels(len(units), sha, fractions))


def test_a_release_with_a_unit_column_reads_the_units_whole():
    sha = "ab" * 32
    fractions = {"confirmation": 0.8, "reserve": 0.2}
    units = pd.Series(np.repeat([f"u{i}" for i in range(500)], 4), name="Unit")
    labels = recompute.part_labels(2000, sha, fractions, units)
    frame = pd.DataFrame({"Col": np.where(labels == recompute.RESERVE, "A", "B"), "Unit": units})
    args = {
        "columns": [{"name": "Col", "kind": "categorical", "levels": [], "missing": []}],
        "max_levels": 30,
        "min_cell": MIN_CELL,
        "population": [],
        "related": [],
    }
    rows = {"seed_sha256": sha, "fractions": fractions, "parts": ["reserve"], "unit_column": "Unit"}
    read = recompute.Release(frame, {**args, "rows": rows})
    assert read.shown["Col"] == ["A"]
    by_row = recompute.Release(
        frame, {**args, "rows": {k: v for k, v in rows.items() if k != "unit_column"}}
    )
    assert by_row.shown["Col"] != ["A"]  # positive control: the row draw reads other rows
    with pytest.raises(recompute.Unproven, match="lacks"):
        recompute.Release(frame.drop(columns="Unit"), {**args, "rows": rows})


def test_a_result_clustered_by_a_unit_is_recomputed_with_the_same_standard_errors(
    tmp_path, monkeypatch
):
    plain = make_table()
    table = plain.assign(Unit=(np.arange(N_ROWS) // 6).astype(str))
    monkeypatch.setattr(sys.modules[__name__], "make_table", lambda: table)
    world = make_world()
    draw = split_draw(hashlib.sha256(world["raw"]).hexdigest())
    frame = analysed(table, ~draw)
    clustered = expected_linear(frame, "Sat", ["Exp", "Size2"], "Unit")
    hc3 = record_of(world, "H1-main")["estimate"]
    used = frame.dropna(subset=["Sat", "Exp", "Size2"])
    assert clustered["residual_df"] == used.Unit.nunique() - 1
    assert clustered["ci_high"] - clustered["ci_low"] != pytest.approx(
        hc3["ci_high"] - hc3["ci_low"]
    )
    record = record_of(world, "H1-main")
    record |= {
        "estimate": clustered,
        "se_method": "cluster_cr1",
        "permutation_units": {"column": "Unit", "n_units": int(used.Unit.nunique())},
    }
    _, report = execute(tmp_path, world)
    assert status_of(report, "H1-main") == "match"
    # positive control: the same result read as HC3 (a saved result without the field) mismatches
    (tmp_path / "hc3").mkdir()
    del record["se_method"]
    _, read_as_hc3 = execute(tmp_path / "hc3", world)
    assert status_of(read_as_hc3, "H1-main") == "mismatch"
    (tmp_path / "lost").mkdir()
    record["se_method"] = "cluster_cr1"
    record["permutation_units"] = {"column": "Absent", "n_units": 3}
    _, lost = execute(tmp_path / "lost", world)
    assert status_of(lost, "H1-main") == "unproven"


def test_the_script_and_the_pipeline_leave_an_outcome_out_of_the_copies_alike():
    from logos_tables.split import split_labels

    rng = np.random.default_rng(5)
    base = pd.DataFrame(
        {
            "a": rng.normal(size=600).round(3),
            "b": rng.normal(size=600).round(3),
            "y": rng.integers(0, 9, 600),
        }
    )
    frame = pd.concat([base, base.iloc[:20].assign(y=lambda d: d["y"] + 1)], ignore_index=True)
    fractions = {"exploration": 0.3, "confirmation": 0.5, "reserve": 0.2}
    sha = "cd" * 32
    mine = recompute.part_labels(len(frame), sha, fractions, None, frame, ["y"])
    assert np.array_equal(mine, split_labels(len(frame), sha, fractions, None, frame, ["y"]))
    # Positive control: read as a column, the outcome breaks the copies and the labels differ.
    assert not np.array_equal(mine, recompute.part_labels(len(frame), sha, fractions, None, frame))


def test_the_script_and_the_pipeline_pick_the_copy_rule_a_split_was_stored_with():
    from logos_tables.split import split_labels

    rng = np.random.default_rng(3)
    latent = rng.integers(0, 8, 4000)
    frame = pd.DataFrame(
        {
            f"c{j}": np.where(rng.random(4000) < 0.6, latent, rng.integers(0, 8, 4000))
            for j in range(5)
        }
    )
    frame.insert(0, "machine_tag", np.arange(4000))
    frame["y"] = rng.normal(size=4000)
    fractions = {"exploration": 0.3, "confirmation": 0.5, "reserve": 0.2}
    sha = "cd" * 32
    for rule, theirs in ((None, "pattern"), ("identity", "identity")):
        mine = recompute.part_labels(4000, sha, fractions, None, frame, ["y"], rule)
        assert np.array_equal(mine, split_labels(4000, sha, fractions, None, frame, ["y"], theirs))
    # Positive control: the two rules draw other rows on this table.
    assert not np.array_equal(
        recompute.part_labels(4000, sha, fractions, None, frame, ["y"], None),
        recompute.part_labels(4000, sha, fractions, None, frame, ["y"], "identity"),
    )


def test_the_script_and_the_pipeline_draw_the_copies_of_a_row_alike():
    from logos_tables.split import split_labels

    rng = np.random.default_rng(5)
    base = pd.DataFrame(
        {
            "row_id": np.arange(5000),
            "age": rng.integers(18, 80, 5000),
            "pay": rng.normal(50, 10, 5000).round(3),
            "hours": rng.normal(40, 5, 5000).round(3),
            "site": [f"s{i % 400}" for i in range(5000)],
        }
    )
    again = base.iloc[:45].copy()
    # an exact duplicate: the row id and the unit repeat too
    frame = pd.concat([base, again], ignore_index=True)
    fractions = {"exploration": 0.3, "confirmation": 0.5, "reserve": 0.2}
    sha = "cd" * 32
    mine = recompute.part_labels(len(frame), sha, fractions, None, frame)
    assert np.array_equal(mine, split_labels(len(frame), sha, fractions, None, frame))
    # Positive control: without the table the copies are drawn alone and the labels differ.
    assert not np.array_equal(mine, recompute.part_labels(len(frame), sha, fractions))
