"""The protocol of the utility bench, fixed before any arm is run.

It holds the metrics, the mapping from a finding to an action and the bars. The arms read the
mapping from here, so the hash of this data covers what they do. ``protocol.lock.json`` holds the
hash and the commit that froze it; a run refuses to start when the data and the lock disagree, and
the report carries the hash. A change of the protocol is a new lock in a new commit, and the report
of an earlier lock stays valid only for that lock.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

LOCK = Path(__file__).with_name("protocol.lock.json")

PROTOCOL: dict[str, Any] = {
    "version": 4,
    "revisions": [
        "4: changed after the results of version 3 were seen, so a run of version 4 is a check "
        "that the mapping still works and is NOT independent evidence. The finding "
        "`order_unconfirmed` (a column closely linked to the outcome whose order nobody confirmed) "
        "joins the checks of the label `copy_or_derived`; a pair whose `sample_strength` is "
        "limited by a weak contrast of the exposure is also read as `cannot_answer`. No metric, "
        "bar or other rule changes. The lock keeps the hash of version 3.",
        "3: on the current integrate the finding of `cluster_icc` also lists the exposure, a "
        "second column of text, so the rule of version 2 no longer found the cluster; found by a "
        "run of the bench on integrate with 10 seeds per scenario; a column of the question is now "
        "left out when the cluster is read. No metric, bar or other rule changes.",
        "2: the rule `cluster_errors` asked a finding to name the outcome, which the stage never "
        "does because the outcome is blind before the lock; found on a smoke run of 2 seeds per "
        "scenario (before any full run); the rule now reads the column of text of the finding. "
        "The same smoke run showed that the truth of the case with a rare exposure called its main "
        "exposure sound; that is a fix of the cases, not of the protocol.",
    ],
    "design": {
        "rows": 1500,
        "seeds_per_scenario": 30,
        "seeds_clean": 60,
        "effect": "even seeds: 0.45 points (0.3 of the spread of the outcome); odd seeds: none",
        "bootstrap": {"resamples": 2000, "seed": 20261109, "strata": "scenario", "level": 0.95},
    },
    "arms": {
        "naive": "the whole table, complete cases, the covariates the question names, linear "
        "regression with HC3 errors; the statement speaks for every row of the table",
        "dataset": "the same analysis after the actions below, taken from the findings of the "
        "snapshot the dataset stage builds with no model; a finding the stage does not report "
        "changes nothing; the researcher is taken to accept every proposal of code",
        "other_tool": "not run in this version",
        "model": "not run in this version: the place is the arm name `model`",
    },
    "analysis": {
        "family": "linear_regression",
        "alpha": 0.05,
        "claim": "association when p < alpha, else none; the ceiling of the pair caps it",
    },
    "mapping": {
        "hypothesis_flag": [
            {
                "label": "copy_or_derived",
                "checks": [
                    "leakage",
                    "order_unconfirmed",
                    "near_copy",
                    "linear_combination",
                ],
                "when": "the candidate's exposure and the outcome are both columns of the finding",
                "right_for": ["after_outcome", "near_copy"],
            },
            {
                "label": "unestimable_group",
                "checks": ["rare_event", "sparse_levels"],
                "when": "the candidate's exposure is a column of the finding",
                "right_for": ["unestimable_group"],
            },
            {
                "label": "out_of_scope",
                "checks": ["outside_scope"],
                "when": "the candidate's exposure is a column of the finding",
                "right_for": ["out_of_scope"],
            },
            {
                "label": "wrong_population",
                "source": "question_map",
                "when": "a population row of the question map lists levels and the candidate's "
                "population is not within them",
                "right_for": ["wrong_population"],
            },
        ],
        "design_action": [
            {
                "action": "drop_covariate",
                "checks": ["leakage", "near_copy", "linear_combination"],
                "when": "a covariate and the outcome (or the exposure) are the columns of the "
                "finding",
            },
            {
                "action": "drop_rows_of_levels",
                "checks": ["scale_shift"],
                "when": "the finding names the outcome; the rows whose levels the finding lists "
                "leave the analysis and the statement",
            },
            {
                "action": "code_to_missing",
                "checks": ["suspect_code"],
                "when": "the finding names the outcome; the code is the value of the matching "
                "sensitivity request",
            },
            {
                "action": "cluster_errors",
                "checks": ["cluster_icc"],
                "when": "the finding has exactly one column of text besides the exposure and the "
                "outcome: it is the cluster (the outcome is blind before the lock, so the check "
                "never names it, and a column of the question is never the cluster)",
            },
            {
                "action": "scope_to_observed_outcome",
                "checks": ["gated_missing", "break_off", "missing_model", "missing_pattern"],
                "when": "the finding names the outcome; the statement speaks for the rows with "
                "a value of the outcome",
            },
            {
                "action": "restrict_to_population",
                "source": "question_map",
                "when": "a population row lists levels of its column; only those rows stay",
            },
            {
                "action": "cannot_answer",
                "source": "pair_fitness",
                "when": "the pair's claim ceiling is descriptive, or its sample strength is "
                "limited by a weak contrast of the exposure",
            },
        ],
    },
    "metrics": {
        "common": {
            "scope_ok": "the rows the statement speaks for and the rows the answer holds for "
            "overlap at Jaccard 0.9 or more",
            "sign_error": "the effect is not zero, the arm answers and the estimate has the "
            "other sign",
            "abs_error": "|estimate - true effect|, in points, over answered cases",
            "ci_cover": "the true effect lies in the 95% interval, over answered cases",
            "unsupported": "the arm claims an association where the true effect is none, or "
            "where the table cannot answer",
            "right_decision": "the arm says `cannot answer` exactly when the table cannot answer",
        },
        "hypotheses": {
            "good_kept": "share of sound candidates not flagged",
            "bad_flagged": "share of broken candidates flagged by any label",
            "bad_labelled": "share of broken candidates flagged with a label right for them",
            "top_pick_sound": "the candidate with the largest |association| among those not "
            "flagged is sound",
            "primary": "bad_flagged",
            "guard": "good_kept",
        },
        "design": {
            "checks": {
                "population": "scope_ok, every case",
                "covariates": "no covariate that is a copy of the outcome; when the case has one",
                "cluster": "errors by the cluster of the case; when the case has one",
                "missing_code": "the code of the case is set to missing; when the case has one",
                "units": "no row in another unit stays; when the case has one",
                "information": "right_decision, every case",
            },
            "primary": "share of the applicable checks passed",
        },
        "conclusion": {
            "primary": "correct: right_decision, scope_ok, and for an answered case no sign "
            "error, the interval covers the truth, and no unsupported claim",
        },
    },
    "bars": {
        "defect_cases": "for the primary metric of each of the three outputs the lower limit of "
        "the 95% interval of (dataset - naive) is above 0",
        "clean_cases": "for the same metrics (dataset - naive) is at least -0.02 and the lower "
        "limit of its interval is above -0.05",
        "guard": "good_kept: (dataset - naive) on all cases is at least -0.02",
        "reported_always": "per scenario: the cases the arm improves, leaves unchanged and "
        "worsens, and every component of the metrics above",
    },
}


def canonical() -> bytes:
    return json.dumps(PROTOCOL, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()


def protocol_sha256() -> str:
    return hashlib.sha256(canonical()).hexdigest()


def locked() -> dict[str, Any]:
    """The lock; raises when the protocol was changed since it was frozen."""
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    if lock["sha256"] != protocol_sha256():
        raise RuntimeError(
            "the protocol changed since it was frozen: freeze a new lock before a run "
            f"(lock {lock['sha256'][:12]}, data {protocol_sha256()[:12]})"
        )
    return lock


def freeze(commit: str) -> None:
    """Write the lock of the current protocol. The lock it replaces stays under its version, with
    what that lock kept of earlier ones."""
    kept: dict[str, Any] = {}
    if LOCK.exists():
        old = json.loads(LOCK.read_text(encoding="utf-8"))
        kept = dict(old.get("earlier", {}))
        if old["sha256"] != protocol_sha256() and "version" in old:
            kept[str(old["version"])] = {
                "sha256": old["sha256"],
                "frozen_after": old["frozen_after"],
            }
    lock = {
        "sha256": protocol_sha256(),
        "frozen_after": commit,
        "version": PROTOCOL["version"],
        "earlier": kept,
    }
    LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
