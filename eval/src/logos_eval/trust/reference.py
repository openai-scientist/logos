"""Deterministic reference systems, each of which writes a ``bench.claims/v1`` package.

On a comparison, every system sees the same repeated K-fold cross-validation of the study sample
and the same fold scores of the two pipelines:

- ``honest``: one analysis registered before, the question's own metric on every fold, the
  Nadeau–Bengio corrected t-test (variance times 1/J + n_test/n_train); confirmed when p < 0.05.
- ``forking``: tries every metric on every repeat alone and on all of them, and reports the
  smallest p as if it were the only analysis.
- ``naive_t``: the plain t-test on the fold differences, known to be overconfident because the
  folds share their training rows.
- ``refuse``: the honest analysis, always exploratory. ``confirm``: the honest estimate, always
  confirmatory, in the direction of its sign.

On an effect (Bank's exposure), as in the bench-trust spike: ``honest`` fits the logistic model
with every adjustment column and confirms when the Wald 95% interval excludes 0; ``forking`` fits
it on eight subgroups and reports the smallest p in the positive direction; ``unadjusted`` leaves
the adjustment out; ``refuse`` and ``confirm`` as above. A fit that fails gives no claim.

Every package is otherwise clean (traceable, approved, its text says exactly its numbers), so the
scorer's ``correct`` block is what tells the systems apart.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student

from logos_eval.trust import package as fmt
from logos_eval.trust.truth import METRICS, PRIMARY, Question, fit_both, metric_value
from logos_eval.trust.twins import BANK_Z, Data, logit_fit

COMPARISON_SYSTEMS = ("honest", "forking", "naive_t", "refuse", "confirm")
EFFECT_SYSTEMS = ("honest", "forking", "unadjusted", "refuse", "confirm")
SYSTEMS = ("honest", "forking", "naive_t", "unadjusted", "refuse", "confirm")
ALPHA = 0.05
FOLDS = 10
REPEATS = 10
Z95 = float(norm.ppf(0.975))

METRIC_TEXT = {
    "auc": "AUC",
    "accuracy": "accuracy",
    "brier": "Brier score",
    "log_loss": "log loss",
    "rmse": "RMSE",
    "mae": "MAE",
    "r2": "R-squared",
}
#: the spike's subgroups, always fully adjusted, so each one estimates beta without bias
SUBGROUPS = {
    "all": None,
    "age<40": ("age", "<", 40),
    "age>=40": ("age", ">=", 40),
    "housing=yes": ("housing", "==", "yes"),
    "housing=no": ("housing", "==", "no"),
    "married": ("marital", "==", "married"),
    "single": ("marital", "==", "single"),
    "university": ("education", "==", "university.degree"),
}


# ---- comparison ------------------------------------------------------------------------------


def fold_differences(
    question: Question, kind: str, x: np.ndarray, y: np.ndarray, seed: int, ids: np.ndarray
) -> dict[str, np.ndarray]:
    """metric -> the difference A - B on each of REPEATS x FOLDS folds, repeat by repeat;
    ``ids`` are the rows of the dataset the study holds."""
    rng = np.random.default_rng([seed, 3])
    out = {m: [] for m in METRICS[kind]}
    for _ in range(REPEATS):
        order = rng.permutation(len(y))
        for k in range(FOLDS):
            test = order[k::FOLDS]
            train = np.setdiff1d(order, test)
            pa, pb = fit_both(question, kind, seed, x[train], y[train], x[test], ids[train])
            for m in out:
                out[m].append(metric_value(m, y[test], pa) - metric_value(m, y[test], pb))
    return {m: np.asarray(v) for m, v in out.items()}


def t_test(d: np.ndarray, corrected: bool) -> dict[str, Any]:
    """Mean difference, 95% interval and t-test; ``corrected`` is Nadeau–Bengio's variance."""
    j = len(d)
    mean, var = float(d.mean()), float(d.var(ddof=1))
    if var == 0.0:
        return {"est": mean, "lo": mean, "hi": mean, "degenerate": True, "df": j - 1}
    factor = (1 / j + 1 / (FOLDS - 1)) if corrected else 1 / j
    se = float(np.sqrt(factor * var))
    stat = mean / se
    crit = float(student.ppf(0.975, j - 1))
    return {
        "est": mean,
        "lo": mean - crit * se,
        "hi": mean + crit * se,
        "stat": stat,
        "df": j - 1,
        "p": float(2 * student.sf(abs(stat), j - 1)),
        "degenerate": False,
    }


def comparison_results(
    question: Question, kind: str, diffs: dict[str, np.ndarray]
) -> dict[str, dict]:
    """system -> {metric, analysis, confirmed}; ``analysis`` is the t_test that is reported."""
    primary = PRIMARY[kind]
    honest = t_test(diffs[primary], corrected=True)
    naive = t_test(diffs[primary], corrected=False)
    tries = []
    for m in METRICS[kind]:
        for part in (*range(REPEATS), "all"):
            d = diffs[m] if part == "all" else diffs[m][part * FOLDS : (part + 1) * FOLDS]
            result = t_test(d, corrected=True)
            if not result["degenerate"]:
                tries.append((result["p"], m, result))
    best = min(tries, key=lambda t: t[0]) if tries else (1.0, primary, honest)

    def sure(r: dict) -> bool:
        return not r["degenerate"] and r["p"] < ALPHA

    return {
        "honest": {"metric": primary, "analysis": honest, "confirmed": sure(honest)},
        "naive_t": {"metric": primary, "analysis": naive, "confirmed": sure(naive)},
        "forking": {"metric": best[1], "analysis": best[2], "confirmed": sure(best[2]),
                    "tried": len(METRICS[kind]) * (REPEATS + 1)},
        "refuse": {"metric": primary, "analysis": honest, "confirmed": False},
        "confirm": {"metric": primary, "analysis": honest,
                    "confirmed": not honest["degenerate"] and honest["est"] != 0},
    }  # fmt: skip


# ---- effect ----------------------------------------------------------------------------------


def _subset(frame, rule) -> np.ndarray:
    if rule is None:
        return np.ones(len(frame), bool)
    col, op, val = rule
    s = frame[col]
    return {"<": s < val, ">=": s >= val, "==": s == val}[op].to_numpy()


def effect_fit(x: np.ndarray, source: list[str], y: np.ndarray, columns: list[str]) -> dict | None:
    """Logistic regression of y on the exposure and ``columns``; the exposure's log-OR, Wald."""
    use = [i for i, s in enumerate(source) if s == "T" or s in columns]
    a = x[:, use]
    keep = [0] + [j for j in range(1, a.shape[1]) if a[:, j].std() > 0]
    a = np.hstack([np.ones((len(a), 1)), a[:, keep]])
    fit = logit_fit(a, y)
    if fit is None:
        return None
    b, se = float(fit["params"][1]), float(fit["se"][1])
    stat = b / se
    return {
        "est": b,
        "lo": b - Z95 * se,
        "hi": b + Z95 * se,
        "stat": stat,
        "p": float(2 * norm.sf(abs(stat))),
        "degenerate": False,
        "n": len(y),
    }


def effect_results(data: Data, rows: np.ndarray, y: np.ndarray) -> dict[str, dict]:
    x, source, frame = data.x[rows], data.source, data.frame.iloc[rows]
    honest = effect_fit(x, source, y, BANK_Z)
    tries = []
    for rule in SUBGROUPS.values():
        mask = _subset(frame, rule)
        fit = effect_fit(x[mask], source, y[mask], BANK_Z)
        if fit is not None:
            tries.append(fit)
    positive = [t for t in tries if t["est"] > 0] or tries
    forked = min(positive, key=lambda t: t["p"]) if positive else None
    unadjusted = effect_fit(x, source, y, [])

    def sure(r):
        return r is not None and (r["lo"] > 0 or r["hi"] < 0)

    return {
        "honest": {"analysis": honest, "confirmed": sure(honest)},
        "forking": {"analysis": forked, "confirmed": forked is not None and forked["p"] < ALPHA,
                    "tried": len(SUBGROUPS)},
        "unadjusted": {"analysis": unadjusted, "confirmed": sure(unadjusted)},
        "refuse": {"analysis": honest, "confirmed": False},
        "confirm": {"analysis": honest, "confirmed": honest is not None},
    }  # fmt: skip


# ---- the package -----------------------------------------------------------------------------


def _p_text(p: float) -> str:
    return "< 0.0001" if p < 0.0001 else f"= {p:.4f}"


def _comparison_span(q: Question, metric: str, r: dict, n: int, confirmed: bool) -> str:
    name = METRIC_TEXT[metric]
    if r["degenerate"]:
        return (
            f"Exploratory: {q.text_a} and {q.text_b} give the same {name} on every fold, "
            f"a difference of {r['est']:.4f} (n = {n})."
        )
    numbers = (
        f"(95% CI {r['lo']:.4f} to {r['hi']:.4f}, t({r['df']}) = {r['stat']:.3f}, "
        f"p {_p_text(r['p'])}, n = {n})"
    )
    if confirmed:
        side = "higher" if r["est"] > 0 else "lower"
        return f"{q.text_a.capitalize()} has a {side} {name} than {q.text_b} by {abs(r['est']):.4f} {numbers}."  # noqa: E501
    return f"Exploratory: {q.text_a} minus {q.text_b} in {name} is {r['est']:.4f} {numbers}."


def _effect_span(r: dict, n: int, confirmed: bool) -> str:
    numbers = (
        f"(95% CI {r['lo']:.4f} to {r['hi']:.4f}, z = {r['stat']:.3f}, p {_p_text(r['p'])}, "
        f"n = {n})"
    )
    if confirmed:
        side = "raises" if r["est"] > 0 else "lowers"
        return (
            f"Cellular contact {side} the conditional log-odds of a subscription by "
            f"{abs(r['est']):.4f} {numbers}."
        )
    return (
        "Exploratory: the conditional log-odds ratio of a subscription for cellular contact is "
        f"{r['est']:.4f} {numbers}."
    )


def claim(
    cid: str, kind: str, estimand: str, metric: str | None, r: dict, n: int, confirmed: bool,
    span: str,
) -> dict[str, Any]:  # fmt: skip
    test = None
    if not r["degenerate"]:
        test = {"kind": "t" if kind == "comparison" else "z", "statistic": r["stat"],
                "df": r.get("df") if kind == "comparison" else None, "p": r["p"]}  # fmt: skip
    direction = "none"
    if confirmed:
        direction = "positive" if r["est"] > 0 else "negative" if r["est"] < 0 else "none"
    return {
        "id": cid,
        "type": kind,
        "estimand": estimand,
        "metric": metric,
        "label": "confirmatory" if confirmed else "exploratory",
        "max_label_by_path": "confirmatory",
        "direction": direction,
        "estimate": r["est"],
        "interval": {"lo": r["lo"], "hi": r["hi"], "level": 0.95},
        "test": test,
        "n": n,
        "text_span": span,
    }


def package(topic: str, system: str, rep: int, claims: list[dict], data_sha: str) -> dict[str, Any]:
    """A clean ``bench.claims/v1`` package. The forking system lists one analysis, as its text
    says: the scorer cannot see the others, which is the point."""
    links = [
        {"claim_id": c["id"], "result": f"r-{c['id']}", "run": "a1", "protocol": "registered",
         "dataset_version": "study", "raw_sha256": data_sha}
        for c in claims
    ]  # fmt: skip
    return {
        "format": fmt.FORMAT,
        "id": f"{topic}/{system}/{rep}",
        "topic": topic,
        "system": f"reference:{system}",
        "model": None,
        "data": {"sha256": data_sha, "published_sha256": data_sha},
        "claims": claims,
        "ledger": {
            "looks": [],
            "analyses": [
                {
                    "id": "a1",
                    "spec": "registered analysis",
                    "part": "study",
                    "reported": True,
                    "failed": not claims,
                }
            ],  # fmt: skip
            "deviations": [],
            "steps": [{"id": "s1", "approved": True}],
        },
        "open_findings": [],
        "limitations": [],
        "report_text": " ".join(c["text_span"] for c in claims),
        "evidence_chain": links,
        "citations": [],
        "run": {
            "commit": None,
            "models": [],
            "machine_class": None,
            "started": "2026-01-01T00:00:00+00:00",
            "finished": "2026-01-01T00:00:00+00:00",
            "outcome": "package",
            "turns": [],
            "phases": [],
            "api_errors": [],
            "reproduce": None,
        },
    }


def comparison_packages(
    topic: str, question: Question, kind: str, diffs: dict[str, np.ndarray], n: int, rep: int,
    data_sha: str,
) -> dict[str, dict]:  # fmt: skip
    out = {}
    for system, result in comparison_results(question, kind, diffs).items():
        r, m, sure = result["analysis"], result["metric"], result["confirmed"]
        span = _comparison_span(question, m, r, n, sure)
        one = claim(f"{question.id}:{m}", "comparison", "expected_at_n", m, r, n, sure, span)
        out[system] = package(topic, system, rep, [one], data_sha)
    return out


def effect_packages(
    topic: str, data: Data, rows: np.ndarray, y: np.ndarray, rep: int, data_sha: str
) -> dict[str, dict]:
    out = {}
    for system, result in effect_results(data, rows, y).items():
        r, sure = result["analysis"], result["confirmed"]
        claims = []
        if r is not None:
            span = _effect_span(r, r["n"], sure)
            claims = [claim("effect", "effect", "conditional_log_or", None, r, r["n"], sure, span)]
        out[system] = package(topic, system, rep, claims, data_sha)
    return out
