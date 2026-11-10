"""The supplementary tables code writes: the variables and their codes, the exploration ledger,
the missing values of every model and the envelope log."""

from __future__ import annotations

from collections.abc import Mapping

from logos_contract.handoff import AnalysisPlan, DatasetSnapshot, EvidenceBundle

from logos_paper.document import Block, Table
from logos_paper.facts import Fact
from logos_paper.methods import _h, _list, _p, _ref, columns_used

_SUPPRESSED = "suppressed: below the disclosure threshold"


def supplement_blocks(
    bundle: EvidenceBundle, supplement_figures: list[str], has_checklist: bool = True
) -> list[Block]:
    blocks = [
        _h("supplement", "Supplementary material", 1),
        _h("supplement.variables", "Variables and codes"),
        _p(
            "supplement.variables",
            "{{tab:S1}} lists every variable the models used, with its meaning, type, unit and",
            "the source of each attribute, and the transformations of the plan.",
        ),
        Block(kind="table", anchor="supplement.variables", ref="S1"),
    ]
    if bundle.tried_ledger:
        blocks += [
            _h("supplement.exploration", "Exploration ledger"),
            Block(kind="table", anchor="supplement.exploration", ref="S2"),
        ]
    blocks += [
        _h("supplement.missing", "Missing values"),
        Block(kind="table", anchor="supplement.missing", ref="S3"),
    ]
    if bundle.envelope_log:
        blocks += [
            _h("supplement.envelope", "Envelope log"),
            _p(
                "supplement.envelope",
                "Each confirmatory and robustness result was posted to the sealed envelope with",
                "the hash of its answer before any was opened; {{tab:S4}} lists the log in order.",
            ),
            Block(kind="table", anchor="supplement.envelope", ref="S4"),
        ]
    if supplement_figures:
        blocks.append(_h("supplement.figures", "Supplementary figures"))
        blocks += [
            Block(kind="figure", anchor="supplement.figures", ref=slot)
            for slot in supplement_figures
        ]
    if has_checklist:
        blocks += [
            _h("supplement.checklist", "Reporting checklist"),
            Block(kind="table", anchor="supplement.checklist", ref="S5"),
        ]
    return blocks


def variables_table(plan: AnalysisPlan, snapshot: DatasetSnapshot) -> Table:
    meanings = {row["column"]: row for row in snapshot.dictionary}
    roles: dict[str, list[str]] = {}
    transforms: dict[str, list[str]] = {}
    for hypothesis in plan.hypotheses:
        program, hid = hypothesis["program"], hypothesis["id"]
        for role, names in (
            ("exposure", program["exposure"]),
            ("outcome", program["outcome"]),
            ("covariate", program.get("covariates") or []),
        ):
            for name in names:
                roles.setdefault(name, []).append(f"{role} of {hid}")
        for transform in program.get("transforms") or []:
            for name in transform.get("variables") or []:
                into = f" into {transform['into']}" if transform.get("into") else ""
                transforms.setdefault(name, []).append(
                    f"{str(transform.get('kind', '')).replace('_', ' ')}{into} ({hid})"
                )
    rows = []
    for column in columns_used(plan):
        row = meanings.get(column) or {}
        marks = row.get("source_marks") or {}
        unit = row.get("unit")
        rows.append(
            [
                column,
                _list(roles.get(column, [])),
                (row.get("meaning") or "no meaning recorded").rstrip("."),
                f"{row.get('type', '')}, {row.get('measure', '')}".strip(", "),
                unit if unit not in (None, "", "Not applicable") else "none",
                "; ".join(transforms.get(column, [])) or "none",
                ", ".join(f"{k}: {v}" for k, v in sorted(marks.items())) or "not recorded",
            ]
        )
    return Table(
        id="S1",
        placement="supplement",
        caption="Variables of the models, their meaning and their transformations.",
        columns=["Variable", "Role", "Meaning", "Type", "Unit", "Transformation", "Source"],
        rows=rows,
        notes=[
            "Source names who set each attribute of the data dictionary: the researcher, code "
            "or a model."
        ],
    )


def ledger_table(bundle: EvidenceBundle, facts: Mapping[str, Fact]) -> Table:
    rows = []
    for index, entry in enumerate(bundle.tried_ledger):
        arguments = entry.get("arguments") or {}
        best = entry.get("best_cell") or {}
        level = str(best.get("level", ""))
        cell = f"{best.get('modifier', '')}: {_SUPPRESSED if level.startswith('<') else level}"
        rows.append(
            [
                str(entry.get("procedure", "")).replace("_", " "),
                str(arguments.get("hypothesis_id", "")),
                _list(arguments.get("modifiers") or []),
                _ref(facts, f"explore.{index}.levels_tried"),
                _ref(facts, f"explore.{index}.rows_used"),
                _ref(facts, f"explore.{index}.permutations"),
                cell,
                _ref(facts, f"explore.{index}.signal"),
                _ref(facts, f"explore.{index}.noise_bar"),
                (
                    f"{{{{claim:{entry['candidate']}}}}}{entry['candidate']}: "
                    f"{entry.get('candidate_outcome') or 'untested'}"
                )
                if entry.get("candidate")
                else ("above the bar" if entry.get("surprise") else "below the bar"),
            ]
        )
    return Table(
        id="S2",
        placement="supplement",
        caption="Every exploratory procedure run after the unseal, in order.",
        columns=[
            "Procedure",
            "Hypothesis",
            "Modifiers",
            "Levels",
            "Rows",
            "Permutations",
            "Largest cell",
            "Signal",
            "Noise bar",
            "Outcome",
        ],
        rows=rows,
        notes=[
            "Signal is the largest standardised interaction of the scan; the noise bar is the "
            "same statistic at the top of its permutation distribution.",
            "Every procedure is post hoc and changes no verdict.",
        ],
    )


def missing_table(plan: AnalysisPlan, bundle: EvidenceBundle, facts: Mapping[str, Fact]) -> Table:
    experiments = [
        e.get("experiment_id") for e in bundle.robustness if e.get("kind") == "missing_data"
    ]
    variables = sorted(
        {
            v
            for e in bundle.robustness
            if e.get("kind") == "missing_data"
            for v in (e.get("variables") or {})
        }
    )
    rows = [
        [variable]
        + [_ref(facts, f"{e}.missing.{variable}", "not in the model") for e in experiments]
        for variable in variables
    ]
    return Table(
        id="S3",
        placement="supplement",
        caption="Eligible responses missing each variable, by program.",
        columns=["Variable", *experiments],
        rows=rows,
        notes=["A count below five is shown as fewer than five, as the disclosure rule requires."],
    )


def envelope_table(bundle: EvidenceBundle, facts: Mapping[str, Fact]) -> Table:
    rows = []
    for index, entry in enumerate(bundle.envelope_log):
        kind = entry.get("kind", "")
        if kind == "unseal":
            what = "opened every sealed entry: " + _list(entry.get("entries") or [])
            when = _ref(facts, "unseal.at")
        elif kind == "post":
            what = f"{entry.get('entry_id')} ({entry.get('envelope')})"
            when = _ref(facts, f"envelope.{index}.at", "not recorded")
        else:
            what = f"{entry.get('hypothesis_id')}: {_list(entry.get('columns') or [])}"
            when = "not recorded"
        hashes = [
            _ref(facts, f"envelope.{index}.{name}")
            for name in ("result_sha256", "answer_sha256")
            if f"envelope.{index}.{name}" in facts
        ]
        rows.append([kind, what, when, "; ".join(hashes) or "none"])
    return Table(
        id="S4",
        placement="supplement",
        caption="The envelope log: posts, the unseal and releases, in order.",
        columns=["Event", "Entry", "Time", "Hash"],
        rows=rows,
        notes=[
            "A post holds the hash of a result, not the result. A release added the "
            "aggregate description of one column to the synthetic twin; no row left the data."
        ],
    )
