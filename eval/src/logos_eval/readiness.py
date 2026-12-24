"""Whether the cases of a comparison can answer their question, before any run is paid for.

For a case with a planted comparison: the rows on each side of the seal, the true difference on
the sealed rows, the half-width the platform expects there (``logos_design.precision``, from the
open rows) and the one those rows really give, both against the smallest difference of the brief,
and how often the reference analysis (``truth.verify``: the difference of the two groups with its
95% interval, read by the rule) gives the right answer or a false one, with its Monte Carlo error.
No model.

``python -m logos_eval.readiness medium [--sub-batch NAME] [--draws N]`` reads the cases and the
seeds of a batch's matrix."""

from __future__ import annotations

import argparse
import json
import math
from typing import Any

import numpy as np

from logos_eval import batch, matrix, plant, truth

Json = dict[str, Any]
#: what a case of a main comparison meets: both half-widths under this share of the smallest
#: difference, the right answer at least this often (yes with an effect, no without one), a false
#: claim at most this often (the nominal level), read with the Monte Carlo error
ROOM, RIGHT, FALSE_CLAIMS = 0.8, 0.8, 0.05


def half_widths(made: plant.Built) -> tuple[float, float]:
    """The half-width of the 95% interval on the sealed rows: the one the platform expects from
    what the open rows show, and the one the sealed rows give. Rows sealed by order can differ
    from the open ones."""
    from logos_design import precision

    spec, outcome = made.spec, made.spec["outcome"]
    sealed = np.zeros(len(made.table), dtype=bool)
    sealed[truth.sealed_rows(spec, made.table)] = True
    groups = made.table.loc[sealed, made.names["planted"]]
    n_a, n_b = (int((groups == level).sum()) for level in spec["planted"]["levels"])

    def seen(rows: np.ndarray) -> float:
        cells = made.table.loc[rows, outcome["column"]]
        if outcome["kind"] == "binary":
            share = float((cells == outcome["positive"]).mean())
            planned = precision.planning_share(share, len(cells))
            return precision.risk_difference(n_a, n_b, planned, planned)
        return precision.mean_difference(float(cells.astype(float).std(ddof=1)), n_a, n_b)

    return seen(~sealed), seen(sealed)


def check(made: plant.Built, draws: int = 1000) -> Json:
    """The numbers of one case, and whether a main comparison can use it."""
    smallest = made.spec["question"]["smallest"]
    sealed = len(truth.sealed_rows(made.spec, made.table))
    part = truth.verify(made, draws=draws)["parts"]["sealed"]
    answer = "yes" if made.spec["planted"]["effect"] else "no"
    right, wrong = part["answers"].get(answer, 0) / draws, part["wrong"] / draws
    expected, given = (h / smallest for h in half_widths(made))

    def error(p: float) -> float:
        return round(math.sqrt(p * (1 - p) / draws), 4)

    return {
        "case": made.case, "seed": made.seed, "open_rows": len(made.table) - sealed,
        "sealed_rows": sealed, "smallest": smallest, "true_difference": part["true_difference"],
        "expected_half_width_over_smallest": round(expected, 3),
        "sealed_half_width_over_smallest": round(given, 3),
        "right_answer": answer, "right": right, "right_error": error(right),
        "false_claims": wrong, "false_claims_error": error(wrong), "draws": draws,
        "ok": max(expected, given) <= ROOM and right >= RIGHT
        and wrong <= FALSE_CLAIMS + 2 * error(FALSE_CLAIMS),
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch")
    parser.add_argument("--sub-batch", default="main comparison")
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args(argv)
    held = json.loads(batch.file_of(args.batch).read_text(encoding="utf-8"))
    cells = [c for c in matrix.cells(held) if c.get("sub_batch") == args.sub_batch]
    fine = True
    for case, seed in dict.fromkeys((c["case"], c["seed"]) for c in cells):
        found = check(plant.make(case, seed), args.draws)
        fine &= found["ok"]
        print(json.dumps(found), flush=True)
    return 0 if fine else 1


if __name__ == "__main__":
    raise SystemExit(main())
