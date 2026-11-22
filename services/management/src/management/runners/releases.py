"""Signed releases of a Local Node: check the receipt, chain it, and keep it.

The Node signs `logos-local-node/receipt/v1\\0` + the exact body text with the Ed25519 key it
paired with. The Platform accepts a release only for the job it belongs to, bound to the job's
dataset version and snapshot, and only as the next link of the Node's ledger. Sending the same
release again returns the first acknowledgement; a different release under the same id is a
conflict. Rows are never changed or deleted.

Receipt v1 carries the rounded whole-snapshot row count (`table_row_count`). Receipt v2 carries
one later family: a missing-data band per column by position (`missingness_band`), a shape and
tail label per requested column (`distribution_band`) or one Spearman coefficient in hundredths
with a pair count rounded down to 10 (`rank_correlation`), a rounded data card (`data_card`),
quality, keys and a fingerprint in call order (`prelude_core`), or rounded complete-case and
split counts (`complete_counts`). These receipts use column positions.
Cards and core answers are rebuilt using registered column names after verification.
"""

import hashlib
import json
import math
import re
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from logos_contract import EXECUTION_RESULTS, EXPERIMENT_DESIGN_EXP_PLAN, JobResult, NodeReceipt
from logos_contract.jobs import (
    DESIGN_NODE_FAMILY_FOR,
    EXPOSURE_SCAN_NODE_FAMILY,
    LEAKAGE_NODE_FAMILY,
    LeakageArgs,
    ProfileResult,
)
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.research.jobs.models import RunnerJob
from management.runners import exposure_releases
from management.runners.design_releases import MODELS as DESIGN_MODELS
from management.runners.design_releases import restore_names, valid_design
from management.runners.execution_releases import FAMILIES as EXECUTION_FAMILIES
from management.runners.execution_releases import (
    matches_execution_job,
    released_execution,
    valid_execution,
)
from management.runners.models import Runner, RunnerRelease
from management.runners.schemas import ReleaseAck

RECEIPT_DOMAIN = b"logos-local-node/receipt/v1\0"
RELEASE_DOMAIN = "logos-local-release/v1\0"
GENESIS = "genesis"
ROUNDING_STEP = 10
MISSING_BANDS = frozenset({"lt_5", "5_20", "gt_20"})
MAX_BAND_COLUMNS = 2000
SHAPES = frozenset({"symmetric", "right_skewed", "left_skewed", "concentrated"})
TAILS = frozenset({"normal_like", "heavy", "unknown"})
MAX_DISTRIBUTION_COLUMNS = 20
MIN_RELATION_ROWS = 100


def _invalid(reason: str) -> APIError:
    return APIError(
        422,
        "RECEIPT_INVALID",
        "The release receipt does not match this job or the Node's key.",
        reason=reason,
    )


def entry_hash(receipt: NodeReceipt) -> str:
    """The Node's ledger hash of a signed receipt: SHA-256 of the receipt as the Node stores it,
    `{"body":<body>,"signature":[<bytes>]}` in compact JSON."""
    signature = ",".join(str(byte) for byte in bytes.fromhex(receipt.signature))
    text = '{"body":' + receipt.body_json + ',"signature":[' + signature + "]}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def release_id(node_id: str, job_id: str) -> str:
    return hashlib.sha256(f"{RELEASE_DOMAIN}{node_id}\0{job_id}".encode()).hexdigest()


def released_table(
    body: dict[str, Any], version: DatasetVersion | None = None
) -> list[dict[str, Any]]:
    """Rebuild table answers from the signed result and registered column names."""
    result = body["result"]
    if body["version"] == 1:
        return [{"rows": result["rounded_rows"], "rounding_step": ROUNDING_STEP}]
    family = result["family"]
    if family == EXPOSURE_SCAN_NODE_FAMILY:
        return result["answers"]
    if family in DESIGN_MODELS:
        return [result["answer"]]
    if family == "complete_counts":
        return _complete_table(result)
    if family == "prelude_core":
        assert version is not None
        names = version.column_names

        def name(p: int) -> str:
            return names[p] or f"v{p + 1}"

        answers = []
        for answer in result["answers"]:
            if answer["family"] == "table_quality":
                columns = {}
                for column in answer["columns"]:
                    dimensions = {}
                    for dimension in ("completeness", "uniqueness"):
                        dimensions[dimension] = {"value": column[dimension]}
                        if column[dimension] is None:
                            dimensions[dimension]["reason"] = column[f"{dimension}_reason"]
                    columns[name(column["p"])] = {
                        **dimensions,
                        "validity": {"value": None, "reason": "no check yet"},
                        "consistency": {"value": None, "reason": "no check yet"},
                    }
                answers.append(
                    {
                        "quality": {
                            "rows": answer["rows"],
                            "duplicate_rows": answer["duplicate_rows"],
                            "unit_candidates": [
                                {
                                    "column": name(u["p"]),
                                    "n_units": u["n_units"],
                                    "n_rows": u["n_rows"],
                                }
                                for u in answer["unit_candidates"]
                            ],
                            "timeliness": {
                                "value": None,
                                "reason": "not shown at this disclosure level",
                            },
                            "columns": columns,
                        }
                    }
                )
            elif answer["family"] == "key_uniqueness":
                answers.append(
                    {
                        "keys": {
                            name(k["p"]): {
                                field: k[field] for field in ("unique", "missing", "row_sequence")
                            }
                            for k in answer["keys"]
                        }
                    }
                )
            else:
                answers.append({"hash": answer["hash"], "rows": answer["rows"]})
        return answers
    if family == "missingness_band":
        return [{"missing_bands": list(result["bands"])}]
    if family == "distribution_band":
        return [{"distribution": [dict(column) for column in result["columns"]]}]
    return [
        {
            "rho_hundredths": result["rho_hundredths"],
            "n": result["n"],
            "rounding_step": ROUNDING_STEP,
        }
    ]


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


CARD_FLAGS = frozenset(
    {
        "high_missing",
        "constant",
        "near_unique",
        "possible_pii",
        "numeric_with_text_codes",
        "free_text",
        "small_categories",
        "top_coded",
    }
)
CARD_GAPS = {
    "node_floor": "The Local Node releases rounded aggregates under its disclosure floor.",
    "strict": "The Local Node applies strict disclosure to this data card.",
    "levels_withheld": (
        "The Local Node withholds category labels and user-missing codes; they are cell values."
    ),
    "quantiles_withheld": (
        "The Local Node withholds quantiles and extremes; only released means and standard "
        "deviations are available."
    ),
}


def _rounded(value: Any) -> bool:
    return _whole(value) and value >= 0 and value % ROUNDING_STEP == 0


def _finite_number(value: int | float) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _one_of(value: Any, choices) -> bool:
    return isinstance(value, str) and value in choices


def _valid_card(result: dict[str, Any]) -> bool:
    if set(result) != {"family", "n_rows", "format", "split", "limits", "variables"}:
        return False
    rows, split, limits, variables = (
        result["n_rows"],
        result["split"],
        result["limits"],
        result["variables"],
    )
    if not _rounded(rows) or rows < 100:
        return False
    if not _one_of(result["format"], ("csv", "tsv", "xlsx", "sav", "zsav", "dta", "parquet")):
        return False
    if (
        not isinstance(limits, list)
        or not all(_one_of(x, CARD_GAPS) for x in limits)
        or len(set(limits)) != len(limits)
        or not {"node_floor", "levels_withheld", "quantiles_withheld"}.issubset(limits)
    ):
        return False
    if not isinstance(variables, list) or not 0 < len(variables) <= MAX_BAND_COLUMNS:
        return False
    for position, v in enumerate(variables):
        if not isinstance(v, dict) or set(v) != {
            "p",
            "t",
            "m",
            "k",
            "r",
            "nv",
            "nm",
            "nd",
            "mean",
            "sd",
            "f",
        }:
            return False
        if not _whole(v["p"]) or v["p"] != position:
            return False
        if not (
            _one_of(v["t"], ("numeric", "string", "date"))
            and _one_of(v["m"], ("nominal", "ordinal", "scale", "count"))
            and _one_of(v["k"], ("single", "multi_response", "free_text", "identifier"))
            and _one_of(v["r"], ("input", "target", "both", "none", "partition", "split"))
        ):
            return False
        for key in ("nv", "nm"):
            if v[key] is not None and (not _rounded(v[key]) or v[key] > rows):
                return False
        if v["nv"] is not None and v["nm"] is not None and v["nv"] + v["nm"] > rows:
            return False
        nd = v["nd"]
        if nd is not None and (not _whole(nd) or nd < 0 or (nd >= 10 and nd % 10)):
            return False
        if nd is not None and nd > rows + ROUNDING_STEP:
            return False
        for key in ("mean", "sd"):
            value = v[key]
            if value is not None and (
                v["m"] not in ("scale", "count")
                or isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not _finite_number(value)
                or (key == "sd" and value < 0)
            ):
                return False
        if not isinstance(v["f"], list) or not all(_one_of(f, CARD_FLAGS) for f in v["f"]):
            return False
        if (
            v["t"] == "string"
            and v["m"] == "scale"
            and v["k"] == "single"
            and "numeric_with_text_codes" not in v["f"]
        ):
            return False
    if not isinstance(split, dict) or set(split) != {
        "method",
        "unit_position",
        "seed",
        "exploration_fraction",
        "n_exploration",
        "n_confirmation",
        "mask_sha256",
    }:
        return False
    if not _one_of(split["method"], ("random_rows", "by_unit")):
        return False
    unit = split["unit_position"]
    if split["method"] == "by_unit":
        if not _whole(unit) or not 0 <= unit < len(variables):
            return False
    elif unit is not None:
        return False
    fraction = split["exploration_fraction"]
    return (
        _whole(split["seed"])
        and 0 <= split["seed"] <= 2**32 - 1
        and isinstance(fraction, (int, float))
        and not isinstance(fraction, bool)
        and 0 <= fraction < 1
        and _rounded(split["n_exploration"])
        and _rounded(split["n_confirmation"])
        and split["n_exploration"] + split["n_confirmation"] <= rows
        and isinstance(split["mask_sha256"], str)
        and re.fullmatch(r"[0-9a-f]{64}", split["mask_sha256"]) is not None
    )


def released_profile(body: dict[str, Any], version: DatasetVersion) -> ProfileResult:
    """Rebuild a card exclusively from the verified receipt and registered metadata."""
    result = body["result"]

    def name(position: int) -> str:
        names = version.column_names or []
        return names[position] if position < len(names) and names[position] else f"v{position + 1}"

    variables = [
        {
            "name": name(v["p"]),
            "position": v["p"],
            "type": v["t"],
            "measure": v["m"],
            "kind": v["k"],
            "role": v["r"],
            "measure_source": "code",
            "values": [],
            "missing_values": [],
            "flags": [*v["f"], "levels_withheld"],
            "summary": {
                "n_valid": v["nv"],
                "n_missing": v["nm"],
                "n_distinct": v["nd"],
                "mean": v["mean"],
                "sd": v["sd"],
            },
        }
        for v in result["variables"]
    ]
    split = dict(result["split"])
    unit = split.pop("unit_position")
    split["unit_column"] = name(unit) if unit is not None else None
    return ProfileResult.model_validate(
        {
            "report": {
                "source": {
                    "filename": version.original_filename,
                    "format": result["format"],
                    "sha256": version.sha256,
                    "size_bytes": version.size_bytes,
                    "dataset_version_id": str(version.id),
                },
                "gaps": [CARD_GAPS[limit] for limit in result["limits"]],
            },
            "variables": variables,
            "n_rows": result["n_rows"],
            "split": split,
            "disclosure": version.disclosure,
        }
    )


def _valid_prelude(result: dict, column_count: int) -> bool:
    if set(result) != {"family", "answers"} or not isinstance(result["answers"], list):
        return False
    if not 1 <= len(result["answers"]) <= 3:
        return False

    def positioned(entries: Any, fields: set[str]) -> bool:
        return (
            isinstance(entries, list)
            and len(entries) <= column_count
            and all(
                isinstance(e, dict)
                and set(e) == fields
                and _whole(e["p"])
                and 0 <= e["p"] < column_count
                for e in entries
            )
            and len({e["p"] for e in entries}) == len(entries)
        )

    def share(value: Any, reason: Any, reasons: tuple[str, ...]) -> bool:
        if value is None:
            return _one_of(reason, reasons)
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and 0 <= value <= 1
            and reason is None
        )

    for a in result["answers"]:
        if not isinstance(a, dict):
            return False
        family = a.get("family")
        if family == "table_quality":
            if set(a) != {"family", "rows", "duplicate_rows", "unit_candidates", "columns"}:
                return False
            rows = a["rows"]
            if not _rounded(rows) or rows < MIN_RELATION_ROWS:
                return False
            if a["duplicate_rows"] is not None and (
                not _rounded(a["duplicate_rows"]) or a["duplicate_rows"] > rows
            ):
                return False
            if not positioned(a["unit_candidates"], {"p", "n_units", "n_rows"}):
                return False
            if any(
                not (
                    _rounded(u["n_units"])
                    and _rounded(u["n_rows"])
                    and u["n_units"] <= u["n_rows"] <= rows
                )
                for u in a["unit_candidates"]
            ):
                return False
            if (
                not positioned(
                    a["columns"],
                    {"p", "completeness", "completeness_reason", "uniqueness", "uniqueness_reason"},
                )
                or not a["columns"]
            ):
                return False
            if any(
                not share(c["completeness"], c["completeness_reason"], ("near_complete",))
                or not share(c["uniqueness"], c["uniqueness_reason"], ("near_unique", "pending"))
                for c in a["columns"]
            ):
                return False
        elif family == "key_uniqueness":
            if set(a) != {"family", "keys"} or not positioned(
                a["keys"], {"p", "unique", "missing", "row_sequence"}
            ):
                return False
            if any(
                not isinstance(k["unique"], bool)
                or not isinstance(k["row_sequence"], bool)
                or (k["missing"] is not None and not _rounded(k["missing"]))
                for k in a["keys"]
            ):
                return False
        elif family == "table_fingerprint":
            if not (
                set(a) == {"family", "hash", "rows"}
                and isinstance(a["hash"], str)
                and re.fullmatch(r"[0-9a-f]{64}", a["hash"])
                and _rounded(a["rows"])
                and a["rows"] >= MIN_RELATION_ROWS
            ):
                return False
        else:
            return False
    return True


def _complete_table(result: dict[str, Any]) -> list[dict[str, Any]]:
    answer = {k: v for k, v in result.items() if k != "family"}
    answer["overlap"] = {"units": 0, "copies": 0} if answer["parts"] is not None else None
    return [answer]


def _valid_complete(result: dict[str, Any], column_count: int) -> bool:
    if set(result) != {
        "family",
        "rows",
        "complete",
        "per_level",
        "distinct",
        "filled",
        "within",
        "parts",
        "mask_digest",
    }:
        return False
    rows = result["rows"]

    def count(n):
        return _whole(n) and 0 <= n <= rows and n % ROUNDING_STEP == 0

    def columns(values, valid):
        return isinstance(values, dict) and all(
            re.fullmatch(r"v[1-9][0-9]{0,3}", key) and int(key[1:]) <= column_count and valid(value)
            for key, value in values.items()
        )

    def levels(values):
        return (
            isinstance(values, list)
            and 1 <= len(values) <= 30
            and all(count(n) and n > 0 for n in values)
            and sum(values) <= rows
        )

    def within(value):
        if not isinstance(value, dict) or set(value) != {"rows", "complete"}:
            return False
        n, complete = value["rows"], value["complete"]
        return (n is None or count(n)) and (
            complete is None or (n is not None and count(complete) and complete <= n)
        )

    parts, mask = result["parts"], result["mask_digest"]
    return (
        _whole(rows)
        and 100 <= rows <= 1_000_000_000
        and count(rows)
        and isinstance(result["complete"], list)
        and len(result["complete"]) <= MAX_BAND_COLUMNS
        and all(count(n) for n in result["complete"])
        and columns(result["per_level"], levels)
        and columns(
            result["distinct"], lambda n: _whole(n) and (0 <= n < ROUNDING_STEP or count(n))
        )
        and columns(result["filled"], count)
        and result["distinct"].keys() <= result["filled"].keys()
        and all(
            (n * ROUNDING_STEP if n < ROUNDING_STEP else n) <= result["filled"][c]
            for c, n in result["distinct"].items()
        )
        and columns(result["within"], within)
        and (
            (parts is None and mask is None)
            or (
                isinstance(parts, dict)
                and set(parts) <= {"exploration", "confirmation", "reserve"}
                and all(count(n) for n in parts.values())
                and sum(parts.values()) <= rows
                and isinstance(mask, str)
                and re.fullmatch(r"[a-f0-9]{64}", mask) is not None
            )
        )
    )


def _complete_for_job(
    result: dict[str, Any], args: dict[str, Any], version: DatasetVersion
) -> list[dict[str, Any]]:
    """Restore the registered names only for columns the associated call requested."""
    if not _valid_complete(result, len(version.column_names)):
        raise _invalid("columns")
    if result["rows"] < max(20 * args.get("min_cell", 1), 100):
        raise _invalid("floor")
    answer = _complete_table(result)[0]
    names = {f"v{p + 1}": name or f"v{p + 1}" for p, name in enumerate(version.column_names)}
    requested = {
        "per_level": [*args.get("per_level", []), *args.get("two_level", [])],
        "distinct": args.get("distinct", []),
        "filled": args.get("distinct", []),
        "within": args.get("within", {}),
    }
    for key, wanted in requested.items():
        values = answer[key]
        names_found = {names[alias]: value for alias, value in values.items()}
        if not names_found.keys() <= set(wanted) or (
            key in ("filled", "within") and names_found.keys() != set(wanted)
        ):
            raise _invalid("complete_columns")
        answer[key] = names_found
    # Absent optional split fields retain the normal logos_tables answer shape.
    if answer["parts"] is None:
        for key in ("parts", "mask_digest", "overlap"):
            del answer[key]
    return [answer]


def _valid_result(version: Any, result: Any, column_count: int = MAX_BAND_COLUMNS) -> bool:
    """Exactly the fields of one registered family, with values the Node's gate can produce."""
    if not isinstance(result, dict):
        return False
    if version == 1:
        rounded = result.get("rounded_rows")
        return (
            set(result) == {"rounded_rows", "rounding_step"}
            and isinstance(rounded, int)
            and not isinstance(rounded, bool)
            and result["rounding_step"] == ROUNDING_STEP
            and rounded >= ROUNDING_STEP
            and rounded % ROUNDING_STEP == 0
        )
    if version != 2:
        return False
    family = result.get("family")
    if not isinstance(family, str):
        return False
    if family == "prelude_core":
        return _valid_prelude(result, column_count)
    if family == "data_card":
        return _valid_card(result)
    if family == EXPOSURE_SCAN_NODE_FAMILY:
        return exposure_releases.valid_result(result)
    if family in DESIGN_MODELS:
        return valid_design(result)
    if family in EXECUTION_FAMILIES.values():
        return valid_execution(result)
    if family == "complete_counts":
        return _valid_complete(result, column_count)
    if family == "missingness_band":
        bands = result.get("bands")
        return (
            set(result) == {"family", "bands"}
            and isinstance(bands, list)
            and 0 < len(bands) <= MAX_BAND_COLUMNS
            and all(isinstance(band, str) and band in MISSING_BANDS for band in bands)
        )
    if family == "distribution_band":
        columns = result.get("columns")
        return (
            set(result) == {"family", "columns"}
            and isinstance(columns, list)
            and 0 < len(columns) <= MAX_DISTRIBUTION_COLUMNS
            and all(
                isinstance(c, dict)
                and set(c) == {"shape", "tails"}
                and c["shape"] in SHAPES
                and c["tails"] in TAILS
                for c in columns
            )
        )
    if family == "rank_correlation":
        rho, n = result.get("rho_hundredths"), result.get("n")
        return (
            set(result) == {"family", "rho_hundredths", "n", "rounding_step"}
            and _whole(rho)
            and -100 <= rho <= 100
            and _whole(n)
            and n >= MIN_RELATION_ROWS
            and n % ROUNDING_STEP == 0
            and result["rounding_step"] == ROUNDING_STEP
        )
    return False


def validate_exploration_failure(job: RunnerJob, result: JobResult) -> None:
    """A signed Node's exploration refusal carries only a fixed diagnostic."""
    calls = (job.request.get("table") or {}).get("calls", [])
    if result.status == "done" or not any(
        call.get("op") in {"leakage", "exposure_scan"} for call in calls
    ):
        return
    if (
        any(
            field is not None
            for field in (
                result.table,
                result.profile,
                result.recomputed,
                result.execution,
                result.environment,
            )
        )
        or re.fullmatch(r"(?:local-node/)?[a-zA-Z0-9.+-]{1,64}", result.runner_version) is None
        or (
            result.status == "failed_technical"
            and result.error not in {"LocalNodeError in run", "UnknownDataset in claim"}
        )
        or (result.status == "snapshot_changed" and result.error is not None)
    ):
        raise _invalid("exploration_failure")


def _closed_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate field")
    return obj


def _matches_leakage_job(job: RunnerJob, digest: dict, result: JobResult) -> bool:
    ask = job.request.get("table") or {}
    calls = ask.get("calls", [])
    if (
        job.request.get("kind") != "table"
        or getattr(job, "engine_key", None) != "dataset"
        or digest.get("stage") != "dataset"
        or digest.get("row_scope") != "exploration"
        or len(calls) != 1
        or ask.get("unsealed")
        or ask.get("scramble_exposure")
        or ask.get("scramble_within")
        or ask.get("scramble_seed")
        or ask.get("blind_outcomes")
        or result.profile is not None
        or result.recomputed is not None
        or result.execution is not None
        or result.environment is not None
        or result.error is not None
    ):
        return False
    try:
        args = LeakageArgs.model_validate(calls[0].get("args"))
    except ValidationError:
        return False
    return args.rows.seed_sha256 == job.request.get("snapshot_sha256")


def verify_receipt(runner: Runner, job: RunnerJob, result: JobResult) -> dict[str, Any]:
    """The signed body, after every check passes."""
    receipt = result.receipt
    if receipt is None or runner.public_key is None:
        raise _invalid("missing")
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(runner.public_key)).verify(
            bytes.fromhex(receipt.signature), RECEIPT_DOMAIN + receipt.body_json.encode("utf-8")
        )
    except (InvalidSignature, ValueError) as error:
        raise _invalid("signature") from error
    try:
        body = json.loads(receipt.body_json)
        digest = body["job"]
        signed_result = body["result"]
        if not isinstance(body, dict) or not isinstance(digest, dict):
            raise ValueError("shape")
    except (ValueError, KeyError, TypeError) as error:
        raise _invalid("shape") from error
    expected = {
        "version": _whole(body.get("version")) and body.get("version") in (1, 2),
        "node": body.get("node_id") == runner.node_id,
        "job": digest.get("job_id") == str(job.id),
        "project": digest.get("project_id") == str(runner.project_id),
        "dataset_version": digest.get("dataset_version_id") == str(job.dataset_version_id),
        "snapshot": digest.get("snapshot_sha256") == job.request.get("snapshot_sha256"),
        "release_id": body.get("release_id") == release_id(str(runner.node_id), str(job.id)),
        "result_shape": _valid_result(body.get("version"), signed_result),
    }
    for reason, passed in expected.items():
        if not passed:
            raise _invalid(reason)
    card = isinstance(signed_result, dict) and signed_result.get("family") == "data_card"
    if job.request.get("kind") == "profile" and not card:
        raise _invalid("profile_family")
    if card:
        ask = job.request.get("profile") or {}
        if (
            job.request.get("kind") != "profile"
            or ask.get("variables")
            or digest.get("row_scope") != "whole"
        ):
            raise _invalid("profile_job")
    core = signed_result.get("family") == "prelude_core"
    if core:
        calls = (job.request.get("table") or {}).get("calls", [])
        families = {
            "quality": "table_quality",
            "keys": "key_uniqueness",
            "hash": "table_fingerprint",
        }
        if (
            job.request.get("kind") != "table"
            or digest.get("row_scope") != "whole"
            or (len(calls) == 1 and calls[0].get("op") == "hash")
            or len(calls) != len(signed_result["answers"])
            or any(
                families.get(c.get("op")) != a["family"]
                for c, a in zip(calls, signed_result["answers"], strict=True)
            )
        ):
            raise _invalid("prelude_job")
    calls = (job.request.get("table") or {}).get("calls", [])
    is_complete = (
        job.request.get("kind") == "table" and len(calls) == 1 and calls[0]["op"] == "complete"
    )
    if is_complete != (signed_result.get("family") == "complete_counts"):
        raise _invalid("complete_job")
    if is_complete:
        args = calls[0]["args"]
        split = args.get("split")
        parts = signed_result["parts"]
        if (
            digest.get("row_scope") != "whole"
            or len(signed_result["complete"]) != len(args["groups"])
            or (split is None) != (parts is None)
            or (split is not None and parts.keys() != split["fractions"].keys())
            or result.profile is not None
            or result.recomputed is not None
            or result.execution is not None
            or result.environment is not None
        ):
            raise _invalid("complete_job")
    leakage = signed_result.get("family") == LEAKAGE_NODE_FAMILY
    asks_leakage = any(call.get("op") == "leakage" for call in calls)
    if leakage != asks_leakage or (leakage and not _matches_leakage_job(job, digest, result)):
        raise _invalid("leakage_job")
    exposure_scan = signed_result.get("family") == EXPOSURE_SCAN_NODE_FAMILY
    asks_exposure = any(call.get("op") == "exposure_scan" for call in calls)
    if exposure_scan != asks_exposure or (
        exposure_scan
        and (
            digest.get("stage") != "hypothesis"
            or digest.get("row_scope") != "exploration"
            or exposure_releases.calls_for_job(job.request, getattr(job, "engine_key", "")) is None
            or len(signed_result["answers"]) != len(calls)
            or any(
                f is not None
                for f in (
                    result.profile,
                    result.recomputed,
                    result.execution,
                    result.environment,
                    result.error,
                )
            )
        )
    ):
        raise _invalid("exposure_job")
    if leakage or exposure_scan:
        try:
            json.loads(receipt.body_json, object_pairs_hook=_closed_object)
        except ValueError as error:
            raise _invalid("exploration_shape") from error
        if (
            set(body)
            != {
                "version",
                "release_id",
                "node_id",
                "job",
                "runtime_sha256",
                "result",
                "previous_hash",
            }
            or set(digest)
            != {
                "job_id",
                "project_id",
                "dataset_version_id",
                "snapshot_sha256",
                "stage",
                "row_scope",
                "request_sha256",
            }
            or any(
                not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
                for value in (body["runtime_sha256"], digest["request_sha256"])
            )
            or (
                body["previous_hash"] != GENESIS
                and (
                    not isinstance(body["previous_hash"], str)
                    or re.fullmatch(r"[0-9a-f]{64}", body["previous_hash"]) is None
                )
            )
        ):
            raise _invalid("leakage_shape")
    design = signed_result.get("family") in DESIGN_MODELS and not leakage
    design_stage = EXPERIMENT_DESIGN_EXP_PLAN.split(".")[0]
    is_design = (
        getattr(job, "engine_key", None) == design_stage
        and job.request.get("kind") == "table"
        and len(calls) == 1
        and calls[0].get("op") in DESIGN_NODE_FAMILY_FOR
    )
    if design != is_design:
        raise _invalid("design_job")
    if design:
        ask = job.request["table"]
        args = calls[0]["args"]
        rows = args.get("rows")
        parts = rows["parts"] if rows else []
        scope = "whole" if not parts else "reserve" if parts == ["reserve"] else "exploration"
        if (
            signed_result["family"] != DESIGN_NODE_FAMILY_FOR[calls[0]["op"]]
            or digest.get("stage") != design_stage
            or digest.get("row_scope") != scope
            or not set(parts) <= {"exploration", "reserve"}
            or ask.get("unsealed")
            or ask.get("scramble_exposure")
            or ask.get("scramble_within")
            or result.profile is not None
            or result.recomputed is not None
            or result.execution is not None
            or result.environment is not None
        ):
            raise _invalid("design_job")
    execution = signed_result.get("family") in EXECUTION_FAMILIES.values()
    if execution != (job.request.get("kind") == "execution"):
        raise _invalid("execution_job")
    if execution:
        stage = EXECUTION_RESULTS.split(".")[0]
        if (
            getattr(job, "engine_key", None) != stage
            or digest.get("stage") != stage
            or not matches_execution_job(signed_result, digest, job.request.get("execution") or {})
        ):
            raise _invalid("execution_job")
    if (
        result.status != "done"
        or (not execution and result.execution is not None)
        or (not execution and not card and not core and result.table != released_table(body))
    ):
        raise _invalid("result")
    return body


async def device_head(db: AsyncSession, device_id) -> tuple[int, str]:
    """The last link of a signed-in device's chain, across all its project connections."""
    from management.node_auth.models import NodeDevice

    last = await db.scalar(
        select(RunnerRelease)
        .join(Runner, Runner.id == RunnerRelease.runner_id)
        .where(Runner.device_id == device_id)
        .order_by(RunnerRelease.received_at.desc(), RunnerRelease.sequence.desc())
        .limit(1)
    )
    if last is not None:
        return last.sequence, last.entry_hash
    device = await db.get(NodeDevice, device_id)
    return (device.ledger_base_sequence, device.ledger_base_hash) if device else (0, GENESIS)


async def head(db: AsyncSession, runner: Runner) -> tuple[int, str]:
    """The last link of the runner's chain: its latest release, or where the Node paired. A
    signed-in device keeps one chain for all its projects."""
    if runner.device_id is not None:
        return await device_head(db, runner.device_id)
    last = await db.scalar(
        select(RunnerRelease)
        .where(RunnerRelease.runner_id == runner.id)
        .order_by(RunnerRelease.sequence.desc())
        .limit(1)
    )
    if last is not None:
        return last.sequence, last.entry_hash
    return runner.ledger_base_sequence or 0, runner.ledger_base_hash or GENESIS


async def existing(db: AsyncSession, receipt: NodeReceipt) -> RunnerRelease | None:
    try:
        body = json.loads(receipt.body_json)
        if not isinstance(body, dict):
            raise ValueError("shape")
    except (ValueError, TypeError) as error:
        raise _invalid("shape") from error
    return await db.scalar(
        select(RunnerRelease).where(RunnerRelease.release_id == body.get("release_id"))
    )


def ack(release: RunnerRelease) -> ReleaseAck:
    return ReleaseAck(
        release_id=release.release_id, entry_hash=release.entry_hash, sequence=release.sequence
    )


async def append(
    db: AsyncSession, runner: Runner, job: RunnerJob, result: JobResult
) -> RunnerRelease:
    """Check the receipt and keep it as the next link of the runner's chain."""
    body = verify_receipt(runner, job, result)
    if body["result"].get("family") == "prelude_core":
        version = await db.get(DatasetVersion, job.dataset_version_id)
        if version is None or not _valid_result(2, body["result"], len(version.column_names)):
            raise _invalid("columns")
        if body["job"]["snapshot_sha256"] != version.sha256:
            raise _invalid("snapshot")
        for call, answer in zip(
            job.request["table"]["calls"], body["result"]["answers"], strict=True
        ):
            if answer["family"] == "table_quality":
                minimum = call.get("args", {}).get("min_cell", 5)
                if answer["rows"] < max(20 * minimum, 100):
                    raise _invalid("floor")
                if len(answer["columns"]) != len(version.column_names):
                    raise _invalid("columns")
            if answer["family"] == "key_uniqueness":
                requested = call.get("args", {}).get("columns", [])
                actual = [version.column_names[k["p"]] or f"v{k['p'] + 1}" for k in answer["keys"]]
                if set(actual) != set(requested):
                    raise _invalid("keys")
        result.table = released_table(body, version)
        result.profile = None
        result.recomputed = None
        result.environment = None
    if body["result"].get("family") == "complete_counts":
        version = await db.get(DatasetVersion, job.dataset_version_id)
        if version is None or body["job"]["snapshot_sha256"] != version.sha256:
            raise _invalid("snapshot")
        args = job.request["table"]["calls"][0]["args"]
        result.table = _complete_for_job(body["result"], args, version)
    if body["result"].get("family") == EXPOSURE_SCAN_NODE_FAMILY:
        version = await db.get(DatasetVersion, job.dataset_version_id)
        if version is None or body["job"]["snapshot_sha256"] != version.sha256:
            raise _invalid("snapshot")
        batch = exposure_releases.calls_for_job(job.request, job.engine_key)
        assert batch is not None
        try:
            result.table = exposure_releases.restore_names(
                body["result"]["answers"],
                batch,
                version.column_names,
            )
        except (ValueError, KeyError, TypeError) as error:
            raise _invalid("exposure_answer") from error
    if body["result"].get("family") in DESIGN_MODELS:
        version = await db.get(DatasetVersion, job.dataset_version_id)
        if version is None or body["job"]["snapshot_sha256"] != version.sha256:
            raise _invalid("snapshot")
        args = job.request["table"]["calls"][0]["args"]
        try:
            result.table = [restore_names(body["result"], args, version.column_names)]
        except (ValueError, KeyError, TypeError) as error:
            reason = (
                "leakage_answer"
                if body["result"]["family"] == LEAKAGE_NODE_FAMILY
                else "design_answer"
            )
            raise _invalid(reason) from error
    if body["result"].get("family") == "data_card":
        version = await db.get(DatasetVersion, job.dataset_version_id)
        if version is None or len(body["result"]["variables"]) != len(version.column_names):
            raise _invalid("columns")
        if body["job"]["snapshot_sha256"] != version.sha256:
            raise _invalid("snapshot")
        if (version.disclosure == "strict") != ("strict" in body["result"]["limits"]):
            raise _invalid("disclosure")
        minimum = (job.request.get("profile", {}).get("options") or {}).get("min_cell", 5)
        if body["result"]["n_rows"] < max(20 * minimum, 100):
            raise _invalid("floor")
        result.profile = released_profile(body, version)
        result.table = None
        result.recomputed = None
        result.environment = None
        version.local_card = result.profile.model_dump(mode="json")
    if execution := body["result"].get("family") in EXECUTION_FAMILIES.values():
        result.execution = released_execution(body["result"])
        result.table = None
        result.profile = None
        result.recomputed = None
        result.environment = None
        result.error = None
    sequence, last_hash = await head(db, runner)
    gap = body.get("previous_hash") != last_hash
    if gap and runner.device_id is None:
        raise APIError(
            409,
            "LEDGER_OUT_OF_ORDER",
            "The release does not follow the last release the Platform holds for this Node.",
            reason="previous_hash",
        )
    assert result.receipt is not None
    release = RunnerRelease(
        runner_id=runner.id,
        job_id=job.id,
        release_id=body["release_id"],
        sequence=sequence + 1,
        entry_hash=entry_hash(result.receipt),
        previous_hash=last_hash,
        dataset_version_id=job.dataset_version_id,
        snapshot_sha256=body["job"]["snapshot_sha256"],
        # Execution results are sealed; the project ledger can show the receipt metadata.
        result={} if execution else (
            {"profile": result.profile.model_dump(mode="json")}
            if result.profile is not None and body["result"].get("family") == "data_card"
            else {"table": result.table}
        ),
        receipt=result.receipt.model_dump(mode="json"),
        # A device's release that skips one (never delivered: its project was disconnected) is
        # kept and flagged for reconciliation instead of blocking every later release.
        chain_gap=gap,
    )
    db.add(release)
    await db.flush()
    return release


async def release_counts(db: AsyncSession, runner_ids: list) -> dict:
    if not runner_ids:
        return {}
    rows = await db.execute(
        select(RunnerRelease.runner_id, func.count())
        .where(RunnerRelease.runner_id.in_(runner_ids))
        .group_by(RunnerRelease.runner_id)
    )
    return dict(rows.all())
