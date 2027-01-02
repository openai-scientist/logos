"""What the sandbox runs for each part of the rows.

A design runs on its development rows with every split the Protocol names (the dry run ran one
repeat on a twin; Execution runs all of them on the real outcome). A design that confirms on the
sealed part then runs once more: the models learn on every development row and are scored once
on the sealed rows, with the paired bootstrap of each comparison (the standard's
``paired_bootstrap_on_sealed``). A design locked as an exploration never reads the sealed rows.

The comparisons follow the design's matrix and its estimand: each model against the baseline
(a prediction, a forecast), each pipeline without one component against the full one (an
ablation), each pair of arms (a comparison of methods)."""

from __future__ import annotations

from itertools import combinations
from typing import Literal

from logos_design.check import plan as sandbox_plan
from logos_design.model import Config, Protocol
from logos_design.standard import CONSTANT, Standard, standard_of

Part = Literal["development", "sealed"]
#: the standard's default when it names no number of draws
BOOTSTRAP_DRAWS = 2000


def pairs(protocol: Protocol) -> list[tuple[str, str]]:
    """(compared, reference) of each comparison the design reads, by configuration id."""
    matrix = [c for c in protocol.matrix if c.role != "estimate"]
    qtype = protocol.question_type
    if qtype in ("describe", "compare_groups", "explore", "cluster"):
        return []
    sets = [c for c in matrix if c.columns]
    if sets:
        # nested sets of columns: each against the one before it, the smallest against the
        # constant baseline, and the largest too when the hypothesis is about it
        chain = [c for c in matrix if c.role == "baseline"][:1] + sets
        found = [(b.id, a.id) for a, b in zip(chain, chain[1:], strict=False)]
        if protocol.decisions.full_against_baseline and len(sets) > 1:
            found.append((chain[-1].id, chain[0].id))
        return found
    if qtype == "compare_methods":
        arms = list(dict.fromkeys(protocol.decisions.arms))
        armed = [c for c in matrix if c.arm in arms]
        if arms and arms[0].startswith("model:"):
            # a later arm is read against an earlier one; the constant baseline is always the
            # reference, so its row says how far a model is above chance
            return [
                (a.id, b.id) if b.model in CONSTANT else (b.id, a.id)
                for a, b in combinations(armed, 2)
            ]
        by_model: dict[str, list[Config]] = {}
        for c in armed:
            by_model.setdefault(c.model, []).append(c)
        found = [(b.id, a.id) for group in by_model.values() for a, b in combinations(group, 2)]
        # each arm also against its model at the default level, as the matrix holds it
        for c in matrix:
            if c.role == "compared" and c.arm in arms:
                defaults = ("baseline", "reference")
                ref = next((r for r in matrix if r.model == c.model and r.role in defaults), None)
                # one comparison per pair: the same difference read the other way round is no
                # second test (I05 read and adjusted each pair twice)
                if ref is not None and {(c.id, ref.id), (ref.id, c.id)}.isdisjoint(found):
                    found.append((c.id, ref.id))
        return found
    baseline = next((c for c in matrix if c.role == "baseline"), None)
    if baseline is None:
        return []
    return [(c.id, baseline.id) for c in matrix if c.role == "compared"]


def run_plan(
    protocol: Protocol,
    part: Part,
    *,
    train_rows: int | None = None,
    standard: Standard | None = None,
) -> dict:
    """The plan.json of one run: every split of the development rows, or the single scoring of
    the sealed rows after them (``train_rows``: how many development rows come first)."""
    s = standard or standard_of(protocol)
    found = sandbox_plan(protocol, s, dry=False)
    found["mode"] = "full"
    if part == "development":
        return found
    if not protocol.validation.sealed:
        raise ValueError("this design was not locked to confirm on the sealed rows")
    if protocol.question_type in ("describe", "compare_groups"):
        # a registered method reads the sealed rows alone: its estimate is the confirmation
        found["scheme"] = "none"
        return found
    if train_rows is None or train_rows < 1:
        raise ValueError("the sealed run needs the number of development rows before it")
    found["train_rows"] = int(train_rows)
    found["scheme"] = "sealed_part"
    metric = protocol.analysis.primary_metric
    compared = pairs(protocol)
    if metric and compared:
        execution = s.execution
        found["paired"] = {
            "metric": metric,
            "pairs": [list(p) for p in compared],
            "draws": int(execution.get("bootstrap_draws", BOOTSTRAP_DRAWS)),
            "seed": int(execution["seed_base"]),
        }
    return found
