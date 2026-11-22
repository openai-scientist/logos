"""The rehearsal: asking the data again what the design asked, and checking the plan's twin and
golden output come out the same. The twin is rebuilt from released aggregates only."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pandas as pd
from logos_analysis.program import golden, outcome_sources
from logos_analysis.twin import draw_twin, synthetic_outcomes, twin_card
from logos_contract import AnalysisPlan, DatasetSnapshot
from logos_contract.artifacts import DataCard, IndexedExperiment
from logos_tables.firewall import screened_call


def _sha256(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _ask(
    args: dict[str, Any], frame: pd.DataFrame, answers: dict[str, str] | None = None
) -> dict[str, Any]:
    """The answer of the ``relations`` operation, as it travels over the wire. ``answers`` keeps
    the wire text of each answer of ``frame`` by its arguments, so the run asks the table the same
    release once (the rehearsal and the cards both ask the logged release)."""
    key = json.dumps(args, sort_keys=True)
    if answers is not None and key in answers:
        return json.loads(answers[key])
    try:
        text = json.dumps(screened_call(frame, "relations", args))
    except (ValueError, KeyError) as error:  # arguments the table cannot answer
        # the message of a pandas error may quote a cell, so only its type is kept
        text = json.dumps({"error": f"the release raised {type(error).__name__}"})
    if answers is not None:
        answers[key] = text
    return json.loads(text)


class NoRelease(ValueError):
    """The plan holds no logged release for a hypothesis; the message says so."""


def _release(plan: AnalysisPlan, hypothesis_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The diagnosis entry of a hypothesis and the release its twin was built from. Raises
    ``NoRelease`` when the plan has no diagnosis entry, no release id or no logged release."""
    problem = NoRelease(f"the plan has no logged release for {hypothesis_id}")
    diagnosis = plan.design_diagnosis or {}
    entry = (diagnosis.get("hypotheses") or {}).get(hypothesis_id)
    release_ids = ((entry or {}).get("twin") or {}).get("releases") or []
    if not release_ids:
        raise problem
    release = next(
        (r for r in diagnosis.get("releases") or [] if r.get("id") == release_ids[0]), None
    )
    if release is None:
        raise problem
    return entry, release


def _min_cell(release: dict[str, Any], fallback: int) -> tuple[int, bool]:
    """The ``min_cell`` the release was logged with, and whether the setting stood in for it."""
    logged = (release.get("args") or {}).get("min_cell")
    return (fallback, True) if logged is None else (int(logged), False)


def cards(
    plan: AnalysisPlan,
    snapshot: DatasetSnapshot,
    primary_frame: pd.DataFrame,
    min_cell: int,
    answers: dict[str, str] | None = None,
) -> dict[str, DataCard]:
    """The card of each hypothesis, built from the answer the primary table gives to the logged
    release. Every analysis of the hypothesis on real data uses this card. A hypothesis whose
    release log has no arguments, or whose release the table cannot answer, has no card. The twin
    card uses the ``min_cell`` of the logged release; ``min_cell`` stands in only for a release
    that logged none. ``answers`` is the answer memory of ``_ask``."""
    found: dict[str, DataCard] = {}
    for hypothesis in plan.hypotheses:
        hid = hypothesis["id"]
        try:
            _, release = _release(plan, hid)
        except NoRelease:
            continue
        if not release.get("args"):
            continue
        answer = _ask(release["args"], primary_frame, answers)
        if "error" in answer:
            continue
        answer = _as_twin_reads(answer, hypothesis, snapshot)
        found[hid] = twin_card(answer, snapshot.dictionary, _min_cell(release, min_cell)[0])
    return found


def _as_twin_reads(answer: dict, hypothesis: dict, snapshot: DatasetSnapshot) -> dict:
    """The answer as the design's twin read it: an outcome the release does not give is drawn from
    the range or the labels the data checks and the dictionary state, as it was at design."""
    outcomes = outcome_sources(hypothesis.get("program") or {})
    return synthetic_outcomes(answer, outcomes, snapshot.dictionary, snapshot.data_checks)


def extend_card(
    plan: AnalysisPlan,
    hypothesis_id: str,
    card: DataCard,
    snapshot: DatasetSnapshot,
    primary_frame: pd.DataFrame,
    column: str,
    min_cell: int,
) -> tuple[DataCard, dict[str, Any] | None]:
    """The card with ``column`` described, and the release that described it.

    The hypothesis's card holds only the variables of its program. A column outside it (the
    negative control outcome, a modifier of the exploration) is described by one more
    ``relations`` release over that column alone, with the population and the rows of the
    hypothesis's logged release and nothing related, answered by the same table operation. Its
    description is merged into a copy of the card; the other variables are unchanged. A card that
    describes the column already comes back as it is with no release. Raises ``ValueError`` with a
    plain reason when the snapshot does not describe the column or the table cannot answer."""
    if card.variable(column) is not None:
        return card, None
    row = next((r for r in snapshot.dictionary if r.get("column") == column), None)
    if row is None:
        raise ValueError(f"the snapshot's dictionary does not describe the column {column}")
    _, release = _release(plan, hypothesis_id)
    logged = release.get("args") or {}
    args = {
        "columns": [
            {
                "name": column,
                "kind": "numeric" if row.get("type") == "numeric" else "categorical",
                "levels": [],
                "missing": list(row.get("missing_values") or []),
            }
        ],
        "related": [],
        "population": list(logged.get("population") or []),
        "min_cell": _min_cell(release, min_cell)[0],
        "max_levels": logged.get("max_levels", 30),
        **({"rows": logged["rows"]} if logged.get("rows") else {}),
    }
    answer = _ask(args, primary_frame)
    if "error" in answer:
        raise ValueError(f"the data could not describe {column}: {answer['error']}")
    described = twin_card(answer, snapshot.dictionary, args["min_cell"]).variable(column)
    if described is None:
        raise ValueError(f"the data could not describe {column}")
    merged = card.model_copy(
        update={
            "variables": [
                *card.variables,
                described.model_copy(update={"position": len(card.variables)}),
            ],
            "n_columns": len(card.variables) + 1,
        }
    )
    return merged, {
        "kind": "release",
        "hypothesis_id": hypothesis_id,
        "columns": [column],
        "related": [],
        "population": args["population"],
        "answer_sha256": _sha256(answer),
    }


def _entry(
    plan: AnalysisPlan,
    snapshot: DatasetSnapshot,
    primary_frame: pd.DataFrame,
    min_cell: int,
    hypothesis: dict[str, Any],
    answers: dict[str, str] | None = None,
) -> dict[str, Any]:
    hid = hypothesis["id"]
    result: dict[str, Any] = {
        "hypothesis_id": hid,
        "release_id": None,
        "answer_equal": False,
        "golden_equal": False,
        "answer_sha256": None,
        "golden_sha256": None,
        "min_cell": None,
        "min_cell_from": None,
        "problem": None,
    }
    try:
        diagnosed, release = _release(plan, hid)
    except NoRelease as error:
        result["problem"] = str(error)
        return result
    result["release_id"] = release["id"]
    if not release.get("args"):
        result["problem"] = (
            f"the release log of {release['id']} has no arguments; "
            "the plan was locked before arguments were logged"
        )
        return result
    used, fell_back = _min_cell(release, min_cell)
    result["min_cell"] = used
    result["min_cell_from"] = (
        "the setting (the release logged none)" if fell_back else "the release"
    )
    answer = _ask(release["args"], primary_frame, answers)
    if "error" in answer:
        result["problem"] = f"the data could not answer {release['id']} again: {answer['error']}"
        return result
    result["answer_sha256"] = _sha256(answer)
    result["answer_equal"] = result["answer_sha256"] == release["answer_sha256"]
    problems: list[str] = []
    if not result["answer_equal"]:
        problems.append(
            f"the answer to {release['id']} hashes to {result['answer_sha256']} "
            f"but the log records {release['answer_sha256']}"
        )
    twin = diagnosed["twin"]
    program = IndexedExperiment.model_validate(hypothesis["program"])
    try:
        answer = _as_twin_reads(answer, hypothesis, snapshot)
        card = twin_card(answer, snapshot.dictionary, used)
        drawn = draw_twin(answer, card, twin["n"], twin["seed"])
        result["golden_sha256"] = golden(program, card, drawn, twin["seed"])["sha256"]
    except ValueError as error:
        problems.append(f"the twin of {hid} could not be rebuilt: {error}")
    else:
        result["golden_equal"] = result["golden_sha256"] == diagnosed["golden"]["sha256"]
        if not result["golden_equal"]:
            problems.append(
                f"the golden output of {hid} hashes to {result['golden_sha256']} "
                f"but the plan records {diagnosed['golden']['sha256']}"
            )
    result["problem"] = "; ".join(problems) or None
    return result


def rehearse(
    plan: AnalysisPlan,
    snapshot: DatasetSnapshot,
    primary_frame: pd.DataFrame,
    min_cell: int,
    answers: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """One entry per hypothesis: whether the logged release is answered the same again and
    whether the twin rebuilt from it gives the plan's golden output. ``answers`` is the answer
    memory of ``_ask``."""
    return [_entry(plan, snapshot, primary_frame, min_cell, h, answers) for h in plan.hypotheses]
