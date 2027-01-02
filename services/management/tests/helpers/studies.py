"""Small studies for the tests of a paper on several of them."""

import json
from datetime import UTC, datetime, timedelta

from management.workspace.writing.bridge import build

NOW = datetime(2026, 12, 25, tzinfo=UTC)
HARM = ("brier", "C1", "C2", "performance", 0.01, "greater")
RANK = ("roc_auc", "C2", "C1", "equivalence", 0.02, "no_difference")


def _design(name: str, compared: tuple, model: str) -> dict:
    metric, _, _, _, margin, direction = compared
    return {
        "design": name, "member": f"m-{name}", "level": "confirmation", "metric": metric,
        "question": "Do the weights matter?", "question_type": "compare_methods",
        "statement": f"On the sealed rows the weights matter by {margin}.",
        "rule": {"text": "The rule.", "smallest_difference": margin,
                 "higher_is_better": metric == "roc_auc"},
        "locked_direction": direction,
        "validation": {"scheme": "repeated_kfold", "folds": 5, "repeats": 5, "tuning": "none"},
        "features": ["x"],
        "configs": [
            {"id": "C1", "model": model, "role": "baseline", "arm": "imbalance:none",
             "arm_label": "No handling"},
            {"id": "C2", "model": model, "role": "compared", "arm": "imbalance:class_weight",
             "arm_label": "Class weight"},
        ],
    }  # fmt: skip


def package_files(*compared: tuple, model: str = "logistic_regression", shift: float = 0.0,
                  conclusion: str = "better_meaningful", products: tuple = ()) -> dict:  # fmt: skip
    """The files of one small confirmation's research package."""
    designs = [_design(f"d{i}", c, model) for i, c in enumerate(compared, start=1)]
    files, readings = {}, []
    for d, (metric, one, other, form, _, direction) in zip(designs, compared, strict=True):
        for part in ("development", "sealed"):
            values = {"C1": 0.15 + shift, "C2": 0.17 + shift}
            estimate = values[one] - values[other]
            key = f"{one}-{other}"
            files[f"results/{d['design']}-{part}.json"] = json.dumps({
                "design": d["design"], "member": d["member"], "part": part,
                "arms": [{"config": c, "metric": metric, "value": v, "folds": 1}
                         for c, v in values.items()],
                "items": [{"key": key, "kind": "comparison", "compared": one, "reference": other,
                           "evidence": {"method": "paired_bootstrap", "estimate": estimate,
                                        "low": estimate - 0.004, "high": estimate + 0.004}}],
            })  # fmt: skip
            said = "equivalent" if form == "equivalence" else conclusion
            readings.append({
                "key": f"{d['design']}/{part}/{key}",
                "decision": {"conclusion": said,
                             "interval": [estimate - 0.004, estimate + 0.004]},
            })  # fmt: skip
        files[f"protocols/{d['design']}.json"] = json.dumps(
            {"question": {"hypothesis": {"direction": direction}}}
        )
    contents = {
        "title": "A study",
        "designs": designs,
        "data": {"rows": 100, "outcome": "y", "positive_class": "1", "dataset": "Data",
                 "sealed": {"rows": 30, "method": "random"}},
        "trace": {"family": {"members": [{"member": d["member"]} for d in designs]},
                  "products": list(products)},
        "reporting": [{"topic": "Leakage", "state": "held", "why": "checked"}],
    }  # fmt: skip
    files["contents.json"] = json.dumps(contents)
    files["readings.json"] = json.dumps(readings)
    return files


def package(*compared: tuple, at: datetime = NOW, **said) -> dict:
    """The three documents of one small confirmation, as ``bridge.build`` makes them."""
    erp, case, evidence = build(
        package_files(*compared, **said),
        locked_at=at,
        started_at=at + timedelta(minutes=5),
        generated_at=NOW,
    )
    return {"erp": erp, "case": case, "evidence": evidence}
