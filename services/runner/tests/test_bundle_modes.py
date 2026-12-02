"""The bundle modes at the runner boundary: a confirm bundle reads the confirmation rows only for
the code a commit names, and a search bundle returns diagnostics and no estimate. The sandbox is a
stand-in that records the rows it was handed, so these rows need no container."""

from __future__ import annotations

import hashlib
import json
import tarfile
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from logos_analysis.sandbox import Limits
from logos_contract import JobLimits, JobRequest
from logos_contract.artifacts import Transform
from logos_contract.jobs import BundleAsk, BundleInput, BundleSplit
from logos_tables.split import CONFIRMATION, EXPLORATION, mask_digest, split_labels

from logos_runner.bundle import _result, bundle
from logos_runner.environment import computation_id
from logos_runner.firewall import FirewallError, check, message_vocabulary
from logos_runner.worker import Worker
from tests.helpers import survey, write_csv
from tests.test_bundle import FRACTIONS, read, run_digest
from tests.test_harness_diagnostics import harness
from tests.test_worker import VERSION

CODE = "def analyze(frame):\n    return {}\n"
CODE_SHA256 = hashlib.sha256(CODE.encode()).hexdigest()
ESTIMATE = {
    "value": 1.0,
    "ci_low": 0.0,
    "ci_high": 2.0,
    "ci90_low": 0.1,
    "ci90_high": 1.9,
    "p_value": 0.5,
    "n_used": 10,
}
DIAGNOSTICS = {
    "outcome_cv_loss": 2.0,
    "exposure_cv_loss": 0.6,
    "overlap_outside_share": 0.0,
    "smd_max": 0.05,
    "converged": True,
    "fold_failures": 0,
    "folds": 5,
}


class Recording:
    """A sandbox that returns what it was given and records the rows and limits it was handed."""

    def __init__(self, found: dict) -> None:
        self.found = found
        self.rows: int | None = None
        self.limits: Limits | None = None
        self.frame: pd.DataFrame | None = None

    def run(self, code: str, parquet: bytes, limits: Limits) -> dict:
        self.frame = pd.read_parquet(BytesIO(parquet))
        self.rows = len(self.frame)
        self.limits = limits
        return self.found


def ask_for(path, sha256, **more) -> JobRequest:
    ask = BundleAsk(
        filename="survey.csv",
        code=more.pop("code", CODE),
        columns=more.pop("columns", ["group", "age", "y"]),
        split=BundleSplit(fractions=FRACTIONS),
        split_mask_sha256=run_digest(path, sha256),
        **more,
    )
    return JobRequest(
        kind="bundle",
        dataset_version_id=VERSION,
        snapshot_sha256=sha256,
        bundle=ask,
        limits=JobLimits(max_seconds=600),
    )


def parts(path, sha256) -> dict[int, int]:
    frame = read(path)
    labels = split_labels(len(frame), sha256, FRACTIONS, None, frame)
    return {part: int((labels == part).sum()) for part in (EXPLORATION, CONFIRMATION)}


@pytest.mark.parametrize("commit", [None, "0" * 64], ids=["no_commit", "other_code"])
def test_a_confirm_bundle_without_its_commit_reads_no_confirmation_row(dataset, commit):
    path, sha256, _ = dataset
    sandbox = Recording({"estimate": ESTIMATE})
    found = bundle(ask_for(path, sha256, purpose="confirm", commit_sha256=commit), path, sandbox)
    assert (found.status, found.not_computed) == ("not_computed", "bundle_mismatch")
    assert found.cause.rule == "code_not_committed"
    assert found.bundle is None
    assert sandbox.rows is None


def test_a_confirm_bundle_with_its_commit_reads_the_confirmation_rows_and_no_others(dataset):
    path, sha256, _ = dataset
    counts = parts(path, sha256)
    sandbox = Recording({"estimate": ESTIMATE})
    found = bundle(
        ask_for(path, sha256, purpose="confirm", commit_sha256=CODE_SHA256), path, sandbox
    )
    assert found.status == "done"
    assert found.bundle.n_rows == sandbox.rows == counts[CONFIRMATION]
    # positive control: the same ask as an explore bundle reads the other part
    explored = Recording({"estimate": ESTIMATE})
    bundle(ask_for(path, sha256), path, explored)
    assert explored.rows == counts[EXPLORATION] != counts[CONFIRMATION]


def test_a_bundle_result_carries_the_id_of_its_computation_and_another_ask_has_another(dataset):
    path, sha256, _ = dataset
    runner = Worker(None, sandbox=Recording({"estimate": ESTIMATE}))  # type: ignore[arg-type]
    first = ask_for(path, sha256)
    other = first.model_copy(
        update={"bundle": first.bundle.model_copy(update={"code": CODE + "# changed\n"})}
    )
    ids = [runner._on_file(r, path).computation_id for r in (first, other)]
    assert ids[0] == computation_id(first)
    assert ids[1] == computation_id(other) != ids[0]


def test_a_search_bundle_returns_diagnostics_and_no_estimate(dataset):
    path, sha256, _ = dataset
    # the container wrote an estimate too: a search never lets it leave
    written = {"estimate": ESTIMATE, "diagnostics": DIAGNOSTICS}
    sandbox = Recording(written)
    request = ask_for(path, sha256, purpose="search", outcome="y", exposure="age")
    found = bundle(request, path, sandbox)
    assert found.status == "done"
    assert found.bundle.estimate is None
    assert found.bundle.diagnostics.folds == 5
    assert sandbox.rows == parts(path, sha256)[EXPLORATION]
    assert sandbox.limits.search.outcome == "y"
    check(found, request)  # the firewall lets a search result through
    # positive control: an explore bundle given the same written result returns the estimate
    explored = bundle(ask_for(path, sha256), path, Recording(written))
    assert explored.bundle.estimate is not None and explored.bundle.diagnostics is None


def run_in_harness(code: str, tmp_path, params: dict | None = None) -> dict:
    """What the sandbox image's harness returns for ``code``, run in process as it runs there."""
    inputs = {
        "bundle.py": code.encode(),
        "input.parquet": pd.DataFrame({"age": [1.0, 2.0]}).to_parquet(),
        "params.json": json.dumps(params or {}).encode(),
    }
    packed = BytesIO()
    with tarfile.open(fileobj=packed, mode="w") as tar:
        for name, content in inputs.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            tar.addfile(member, BytesIO(content))
    return harness.run(packed.getvalue(), tmp_path)


@pytest.mark.parametrize(
    ("code", "module"),
    [
        ("import torch_absent_from_the_image\n", None),
        ("import torch\n", "torch"),
        ('__import__("cell_" + "Female")\n', None),
        ("raise ValueError('x')\n", None),
    ],
    ids=["unlisted_name", "listed_name", "name_built_from_a_cell", "not_an_import"],
)
def test_a_failed_import_names_its_module_only_from_the_closed_list(
    dataset, tmp_path, code, module
):
    path, sha256, _ = dataset
    request = ask_for(path, sha256, code=code)
    found = _result(run_in_harness(code, tmp_path), 2, known=message_vocabulary(request.bundle))
    assert found.bundle.error.module == module
    check(found, request)  # what leaves is inside the firewall
    if code.startswith("import torch\n"):
        assert found.bundle.error.type == "ModuleNotFoundError"
        assert found.bundle.error.phase == "import"
    # the firewall is the last check: a module off the list never leaves, even if set by hand
    forged = found.model_copy(
        update={
            "bundle": found.bundle.model_copy(
                update={
                    "error": found.bundle.error.model_copy(
                        update={"type": "ModuleNotFoundError", "module": "cell_Female"}
                    )
                }
            )
        }
    )
    with pytest.raises(FirewallError):
        check(forged, request)


@pytest.mark.parametrize(
    ("code", "message"),
    [
        # a row value, a quoted level and a number in the exception text never leave
        (
            "def analyze(frame):\n"
            "    raise ValueError(f\"age {frame['age'].iloc[0]} not in 'Female' of col age_x1\")\n",
            "age not in of col age_x1",
        ),
        # positive control: a text that holds no value leaves unchanged
        ("def analyze(frame):\n    raise ValueError('column age_x1 has no levels')\n", None),
        # an unquoted word that is no column, no word of the code and no library word is withheld;
        # the identifier the code names (age_x1) and the library's words stay
        (
            "def analyze(frame):\n"
            "    town = 'Spring' + 'field'\n"
            "    raise ValueError(f'no rows for {town} in age_x1')\n",
            "no rows for _ in age_x1",
        ),
    ],
    ids=["values_scrubbed", "no_values_unchanged", "unquoted_word_withheld"],
)
def test_a_failure_text_leaves_without_a_value_and_keeps_the_identifiers(
    dataset, tmp_path, code, message
):
    path, sha256, _ = dataset
    request = ask_for(path, sha256, code=code)
    found = _result(run_in_harness(code, tmp_path), 2, known=message_vocabulary(request.bundle))
    error = found.bundle.error
    assert (error.type, error.phase) == ("ValueError", "analyze")
    assert error.message == (message or "column age_x1 has no levels")
    check(found, request)
    for text in ("age 1.0", "Springfield"):  # the firewall holds the text to what the scrub leaves
        forged = found.model_copy(
            update={
                "bundle": found.bundle.model_copy(
                    update={"error": error.model_copy(update={"message": text})}
                )
            }
        )
        with pytest.raises(FirewallError):
            check(forged, request)


def test_a_fold_the_hooks_cannot_fit_returns_its_scrubbed_text_and_bundle_line(dataset, tmp_path):
    code = (
        "def fit_outcome(train):\n"
        "    raise TypeError(f\"no fit for {train['age'].iloc[0]} in 'Female'\")\n"
        "def predict_outcome(model, test):\n    return [model] * len(test)\n"
    )
    search = {"outcome": "age", "exposure": None, "folds": 2, "seed": 1, "overlap_bounds": [0, 1]}
    path, sha256, _ = dataset
    request = ask_for(path, sha256, purpose="search", outcome="y", exposure="age", code=code)
    found = _result(
        run_in_harness(code, tmp_path, {"search": search}),
        2,
        "search",
        known=message_vocabulary(request.bundle),
    )
    folds = found.bundle.diagnostics
    assert folds.fold_failures == 2 and not folds.converged
    assert folds.fold_error.model_dump(exclude_none=True) == {
        "type": "TypeError",
        "line": 2,
        "phase": "analyze",
        "message": "no fit for in",
    }
    check(found, request)
    # the fold's failure is held to the same rules as the run's: a line the bundle lacks, a hook
    # outside a missing attribute and a word of the data are each refused
    for update in ({"line": 99}, {"hook": "fit_outcome"}, {"message": "no fit for Springfield"}):
        forged = folds.model_copy(update={"fold_error": folds.fold_error.model_copy(update=update)})
        with pytest.raises(FirewallError):
            check(
                found.model_copy(
                    update={"bundle": found.bundle.model_copy(update={"diagnostics": forged})}
                ),
                request,
            )


HOOKS = (
    "def fit_outcome(train):\n    return float(train['age'].mean())\n"
    "def predict_outcome(model, test):\n    return [model] * len(test)\n"
    "def fit_exposure(train):\n    return 0.5\n"
    "def predict_exposure(model, test):\n    return [model] * len(test)\n"
)
SEARCH = {
    "outcome": "age",
    "exposure": "age",
    "folds": 2,
    "seed": 1,
    "overlap_bounds": [0.05, 0.95],
}


@pytest.mark.parametrize(
    ("code", "hook"),
    [
        (HOOKS.replace("def fit_exposure", "def fit_other"), "fit_exposure"),
        (HOOKS.replace("def predict_outcome", "def predict_other"), "predict_outcome"),
        (HOOKS, None),  # control: a bundle with all four hooks is scored
    ],
    ids=["no_fit_exposure", "no_predict_outcome", "all_hooks"],
)
def test_a_search_bundle_without_a_hook_names_it_through_bundle(dataset, tmp_path, code, hook):
    path, sha256, _ = dataset
    request = ask_for(path, sha256, purpose="search", outcome="y", exposure="age")
    found = bundle(request, path, Recording(run_in_harness(code, tmp_path, {"search": SEARCH})))
    check(found, request)
    if hook is None:
        assert found.status == "done" and found.bundle.diagnostics.folds == 2
    else:
        assert found.bundle.error.type == "AttributeError"
        assert (found.bundle.error.hook, found.bundle.error.phase) == (hook, "analyze")
    # a hook name off the closed list never leaves
    forged = {"type": "AttributeError", "phase": "analyze", "hook": "cell_x"}
    made_up = _result({"error": forged}, 2)
    assert made_up.bundle.error.hook is None


def smallest_level(path, sha256) -> int:
    frame = read(path)
    labels = split_labels(len(frame), sha256, FRACTIONS, None, frame)
    return int(frame.loc[labels == EXPLORATION, "group"].value_counts().min())


# (exposure, min_cell relative to the smallest exposure level, n_used) -> the job's not_computed
DISCLOSURE = [
    pytest.param("group", 1, None, "small_exposure_level", id="exposure_level_below_min_cell"),
    pytest.param("group", 0, None, None, id="every_level_at_min_cell"),
    # the file's numbers arrive as text: a measured exposure still has no levels to count
    pytest.param("age", None, None, None, id="measured_exposure_read_as_text"),
    pytest.param(None, None, 4, "small_estimate_support", id="own_support_below_min_cell"),
    pytest.param(None, None, 5, None, id="own_support_at_min_cell"),
]


@pytest.mark.parametrize(("exposure", "above", "n_used", "expected"), DISCLOSURE)
def test_a_bundle_whose_exposure_level_or_own_support_is_small_is_withheld(
    dataset, exposure, above, n_used, expected
):
    path, sha256, _ = dataset
    smallest = smallest_level(path, sha256)
    min_cell = 5 if above is None else smallest + above
    n_used = parts(path, sha256)[EXPLORATION] if n_used is None else n_used
    estimate = {**ESTIMATE, "n_used": n_used}
    request = ask_for(path, sha256, exposure=exposure, min_cell=min_cell)
    found = bundle(request, path, Recording({"estimate": estimate}))
    assert found.not_computed == ("disclosure" if expected else None)
    assert (found.cause.rule if found.cause else None) == expected
    if expected is None:
        assert found.status == "done" and found.bundle.support == "stated_by_code"
        check(found, request)
    else:
        assert found.status == "not_computed" and found.bundle is None
        check(found, request)  # the cause leaves the runner: the firewall lets it through
        # the cause names the rule, column and floor; the level and the count are the small cell
        assert found.cause.min_cell == min_cell
        assert found.cause.model_dump(exclude_none=True).keys() <= {"rule", "column", "min_cell"}
        if expected == "small_exposure_level":
            assert found.cause.column == "group"


@pytest.mark.parametrize(
    ("recorded_measured", "expected"),
    [(True, None), (False, "small_exposure_level")],
    ids=["measured_exposure_with_rare_tail_value", "categorical_code_with_rare_level"],
)
def test_a_dataset_measured_exposure_is_not_withheld_for_a_rare_tail_value(
    tmp_path, recorded_measured, expected
):
    frame = survey()
    dose = np.arange(len(frame)) % 3  # a coarse grid: 3 distinct values, one rare tail value below
    dose[:8] = 9
    frame["dose"] = dose
    path, sha256 = write_csv(frame, tmp_path)
    labels = split_labels(len(read(path)), sha256, FRACTIONS, None, read(path))
    tail = int(((labels == EXPLORATION) & (frame["dose"] == 9).to_numpy()).sum())
    assert 0 < tail < 5  # the rare value is a small level of the exploration rows
    request = ask_for(
        path,
        sha256,
        columns=["group", "dose", "y"],
        exposure="dose",
        measured=["dose"] if recorded_measured else [],
    )
    found = bundle(request, path, Recording({"estimate": ESTIMATE}))
    assert (found.cause.rule if found.cause else None) == expected
    assert found.status == ("done" if expected is None else "not_computed")


def test_a_bundle_over_a_table_with_a_unit_column_releases_the_count_of_units_and_no_row(dataset):
    path, sha256, _ = dataset
    frame = read(path)
    labels = split_labels(len(frame), sha256, FRACTIONS, frame["age"], frame)
    request = ask_for(path, sha256, purpose="confirm", commit_sha256=CODE_SHA256)
    request.bundle.split = BundleSplit(fractions=FRACTIONS, unit_column="age")
    request.bundle.split_mask_sha256 = mask_digest(labels)
    found = bundle(request, path, Recording({"estimate": ESTIMATE}))
    wanted = frame.loc[labels == CONFIRMATION, "age"]
    assert found.bundle.n_rows == len(wanted)
    assert found.bundle.n_units == wanted.nunique() < found.bundle.n_rows
    check(found, request)
    # control: a table with no unit column has no count of units
    assert (
        bundle(ask_for(path, sha256), path, Recording({"estimate": ESTIMATE})).bundle.n_units
        is None
    )
    # a result that names more units than rows is refused
    forged = found.model_copy(
        update={"bundle": found.bundle.model_copy(update={"n_units": found.bundle.n_rows + 1})}
    )
    with pytest.raises(FirewallError):
        check(forged, request)


def test_a_bundle_hands_the_code_a_derived_column_made_from_the_recipe_and_counts_its_empty_rows(
    tmp_path,
):
    table = survey()
    table.loc[::10, "age"] = "0"  # a divisor of 0 has no ratio
    path, sha256 = write_csv(table, tmp_path)
    frame = read(path)
    labels = split_labels(len(frame), sha256, FRACTIONS, None, frame)
    part = frame.loc[labels == EXPLORATION]
    y, age = (pd.to_numeric(part[c]) for c in ("y", "age"))
    planted = y / age.where(age != 0)  # the recipe: a ratio, empty where the divisor is 0
    recipe = Transform(kind="ratio", variables=["y", "age"], into="age_per_y")
    request = ask_for(
        path,
        sha256,
        columns=["group", "age_per_y"],
        derive=[recipe],
        exposure="age_per_y",
        outcome="group",
        purpose="search",
        min_cell=1,
    )
    sandbox = Recording({"diagnostics": DIAGNOSTICS})
    found = bundle(request, path, sandbox)
    assert found.status == "done"
    assert list(sandbox.frame.columns) == ["group", "age_per_y"]  # the sources stay behind
    assert sandbox.frame["age_per_y"].to_numpy() == pytest.approx(planted.to_numpy(), nan_ok=True)
    assert 0 < planted.isna().sum() < len(planted)  # the control: some rows are empty, not all
    assert found.bundle.derived_empty == {"age_per_y": int(planted.isna().sum())}
    check(found, request)


def test_a_bundle_makes_a_made_outcome_and_a_scale_on_the_part_and_counts_their_empty_rows(
    tmp_path,
):
    table = survey()
    table.loc[::10, "age"] = ""  # a source with no value leaves the scale empty
    table.loc[::7, "group"] = ""  # and the made outcome
    path, sha256 = write_csv(table, tmp_path)
    frame = read(path)
    labels = split_labels(len(frame), sha256, FRACTIONS, None, frame)
    part = frame.loc[labels == EXPLORATION]
    y, age = (pd.to_numeric(part[c], errors="coerce") for c in ("y", "age"))
    planted_scale = (y + age) / 2
    planted_outcome = part["group"].where(
        part["group"].isna(), (part["group"] == "b").map({True: "1", False: "0"})
    )
    request = ask_for(
        path,
        sha256,
        columns=["is_b", "mean_ya"],
        derive=[
            Transform(kind="binarize", variables=["group"], levels=["b"], into="is_b"),
            Transform(kind="scale_mean", variables=["y", "age"], into="mean_ya"),
        ],
        outcome="is_b",
        exposure="mean_ya",
        purpose="search",
        min_cell=1,
    )
    sandbox = Recording({"diagnostics": DIAGNOSTICS})
    found = bundle(request, path, sandbox)
    assert found.status == "done"
    assert list(sandbox.frame.columns) == ["is_b", "mean_ya"]
    assert sandbox.frame["is_b"].tolist() == planted_outcome.tolist()
    assert sandbox.frame["mean_ya"].to_numpy() == pytest.approx(
        planted_scale.to_numpy(), nan_ok=True
    )
    assert 0 < planted_outcome.isna().sum() < len(part)  # the control: some rows are empty
    assert found.bundle.derived_empty == {
        "is_b": int(planted_outcome.isna().sum()),
        "mean_ya": int(planted_scale.isna().sum()),
    }
    check(found, request)


def test_a_bundle_with_an_input_specification_prepares_the_part_as_the_registry_does(tmp_path):
    table = survey()
    table["age"] = (
        (np.exp(np.random.default_rng(3).normal(3.5, 1.2, len(table)))).round(2).astype(str)
    )
    table.loc[::9, "age"] = "-99"  # a code the data card declares missing
    path, sha256 = write_csv(table, tmp_path)
    frame = read(path)
    labels = split_labels(len(frame), sha256, FRACTIONS, None, frame)
    part = frame.loc[labels == EXPLORATION]
    age, y = (pd.to_numeric(part[c]) for c in ("age", "y"))
    steps = [
        Transform(kind="zscore", variables=["age"], into="age_z"),
        Transform(kind="ratio", variables=["y", "age"], into="y_per_age"),
    ]
    request = ask_for(
        path,
        sha256,
        columns=["group", "age_z", "y_per_age"],
        derive=steps,
        input=BundleInput(declared_missing={"age": ["-99"]}, complete_on=["age_z", "y_per_age"]),
        exposure="age_z",
        outcome="group",
        purpose="search",
        min_cell=1,
    )
    sandbox = Recording({"diagnostics": DIAGNOSTICS})
    assert bundle(request, path, sandbox).status == "done"
    kept = age != -99  # the coded rows are out before the ratio and the z-score read them
    planted_z = (age[kept] - age[kept].mean()) / age[kept].std(ddof=1)
    assert sandbox.frame["age_z"].to_numpy() == pytest.approx(planted_z.to_numpy())
    assert sandbox.frame["y_per_age"].to_numpy() == pytest.approx((y[kept] / age[kept]).to_numpy())
    # a z-score read over the whole table is another number: the part is the reference population
    whole = pd.to_numeric(frame["age"])
    whole = whole[whole != -99]
    over_table = ((age[kept] - whole.mean()) / whole.std(ddof=1)).to_numpy()
    assert np.abs(over_table - planted_z.to_numpy()).max() > 0.05
    # control: with no input specification the coded -99 is a number the ratio reads
    legacy = ask_for(
        path,
        sha256,
        columns=["group", "y_per_age"],
        derive=steps[1:],
        exposure="y_per_age",
        outcome="group",
        purpose="search",
        min_cell=1,
    )
    old = Recording({"diagnostics": DIAGNOSTICS})
    assert bundle(legacy, path, old).status == "done"
    assert len(old.frame) == len(part) > len(sandbox.frame)
    assert old.frame["y_per_age"].to_numpy() == pytest.approx((y / age).to_numpy())  # -99 read


def test_a_raw_column_a_recipe_reads_that_the_file_lacks_is_a_missing_variable_not_a_firewall_error(
    dataset,
):
    path, sha256, _ = dataset
    request = ask_for(
        path,
        sha256,
        columns=["group", "per_age"],
        derive=[Transform(kind="ratio", variables=["nosuch", "age"], into="per_age")],
        input=BundleInput(complete_on=["per_age"]),
    )
    found = bundle(request, path, Recording({"estimate": ESTIMATE}))
    assert (found.status, found.not_computed) == ("not_computed", "missing_variable")
    assert (found.cause.column, found.missing_columns) == ("nosuch", ["nosuch"])
    assert check(found, request) == found
