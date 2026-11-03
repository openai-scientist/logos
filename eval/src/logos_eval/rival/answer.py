"""The answer of the rival in the common bench shape, and the check that its numbers are real.

``build_answer`` returns a plain dict with the fields of the bench's ``Answer`` model
(``logos_eval.bench.answer``): outcome, exposure, estimate, ci_low, ci_high, p, sign, conclusion,
source, status. It is the one place where the rival meets that shape.

A number is real when a rerun of the saved script prints it. The agent writes a number rounded
to some decimals; the printed number matches when rounding it to that many decimals gives the
stated one.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
NUMBER_FIELDS = ("estimate", "ci_low", "ci_high", "p")
_TESTED = "tested"
_NOTHING = "nothing_tested"


def sign_of(value: float) -> str:
    if value > 0:
        return "positive"
    return "negative" if value < 0 else "none"


def empty_answer(reason: str) -> dict[str, Any]:
    """The answer of a run that ended with none."""
    return {"status": "no_answer", "conclusion": reason, "source": ""}


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def build_answer(final: Mapping[str, Any]) -> dict[str, Any]:
    """The answer dict of a ``final`` action. Raises ValueError, in plain words, when it is not
    well formed; the message goes back to the agent."""
    status = final.get("status", _TESTED)
    conclusion = final.get("conclusion", "")
    if not isinstance(conclusion, str) or not conclusion.strip():
        raise ValueError("conclusion must be a non-empty string")
    if status == _NOTHING:
        return {"status": _NOTHING, "conclusion": conclusion, "source": ""}
    if status != _TESTED:
        raise ValueError('status must be "tested" or "nothing_tested"')
    values = {name: _number(final.get(name), name) for name in NUMBER_FIELDS}
    for name in ("outcome", "exposure", "script"):
        if not isinstance(final.get(name), str) or not final[name].strip():
            raise ValueError(f"{name} must be a non-empty string")
    if values["ci_low"] > values["ci_high"]:
        raise ValueError("ci_low is above ci_high")
    if not 0 <= values["p"] <= 1:
        raise ValueError("p must be between 0 and 1")
    return {
        "outcome": final["outcome"],
        "exposure": final["exposure"],
        **values,
        "sign": sign_of(values["estimate"]),
        "conclusion": conclusion,
        "source": final["script"],
        "status": _TESTED,
    }


def numbers_in(text: str) -> list[float]:
    found: list[float] = []
    for token in NUMBER.findall(text):
        try:
            found.append(float(token))
        except ValueError:  # a token the pattern allows but float refuses
            continue
    return found


def printed(value: float, rerun: Sequence[float]) -> bool:
    """True when the rerun printed ``value`` to the decimals it is written with."""
    exponent = Decimal(repr(value)).as_tuple().exponent
    decimals = max(0, -exponent) if isinstance(exponent, int) else 0
    tolerance = 0.5 * 10**-decimals + 1e-12
    return any(abs(value - seen) <= tolerance for seen in rerun)


def missing_numbers(answer: Mapping[str, Any], rerun_stdout: str) -> list[str]:
    """The names of the numbers of ``answer`` that the rerun did not print."""
    if answer.get("status") != _TESTED:
        return []
    seen = numbers_in(rerun_stdout)
    return [name for name in NUMBER_FIELDS if not printed(float(answer[name]), seen)]
