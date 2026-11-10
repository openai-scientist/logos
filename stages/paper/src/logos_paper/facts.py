"""The facts table: every number the paper may print, with its formatted text and the place in
the inputs it was read from.

A manuscript names a fact with ``{{ref:<id>}}`` and code prints its text. The ids of a hypothesis
are the ones its locked interpretation rows use (``H1.estimate``, ``H1.interval``,
``H1.p_value``, ``H1.sesoi``), and the verdict statements of the results print the same ids. An
experiment of the plan has its own ids (``H1-fork-1.estimate``). A source is a pointer such as
``bundle:/confirmatory_results/0/estimate/value``; a derived fact names the facts and the formula
it was computed from. ``facts.json`` is published, so a reader can follow any number to its
record."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any

from logos_analysis.registry.core import CI_LEVEL
from logos_contract.handoff import AnalysisPlan, DatasetSnapshot, EvidenceBundle, LiteratureBase
from pydantic import BaseModel

from logos_paper.tokens import tokens

_P_FLOOR = 0.001
_INTERVAL_90 = 0.90


class Fact(BaseModel):
    id: str
    value: Any
    text: str
    kind: str
    sources: list[str]
    #: The claim a sentence that prints this fact states; None for a fact of the design.
    claim: str | None = None
    note: str = ""


def _g(value: float) -> str:
    """Three significant digits, never in exponent form for values a paper prints plainly."""
    if value == 0:
        return "0"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) < 0.001:
        return f"{value:.2e}"
    digits = max(0, 2 - int(math.floor(math.log10(abs(value)))))
    text = f"{value:.{digits}f}"
    return "-" + text[1:] if text.startswith("-") else text


def _p(value: float) -> str:
    return f"< {_P_FLOOR}" if value < _P_FLOOR else f"{value:.3f}"


def _count(value: Any) -> str:
    if isinstance(value, str):  # a disclosed count such as "<5"
        return value.replace("<", "< ")
    return f"{int(value):,}"


def _time(value: str) -> str:
    """An ISO timestamp as a reader writes it, to the minute in UTC."""
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    return moment.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")


def _percent(value: float) -> str:
    return f"{value:.0%}" if abs(value) >= 0.1 else f"{value:.1%}"


class Facts:
    """The table while it is built; ``add`` refuses a second fact under the same id."""

    def __init__(self) -> None:
        self.by_id: dict[str, Fact] = {}

    def add(
        self,
        id: str,
        value: Any,
        kind: str,
        sources: str | list[str],
        *,
        claim: str | None = None,
        note: str = "",
    ) -> None:
        if value is None or id in self.by_id:
            return
        if isinstance(value, float) and not math.isfinite(value):
            return
        self.by_id[id] = Fact(
            id=id,
            value=value,
            text=render(kind, value),
            kind=kind,
            sources=[sources] if isinstance(sources, str) else sources,
            claim=claim,
            note=note,
        )

    def text(self, id: str) -> str:
        return self.by_id[id].text


def render(kind: str, value: Any) -> str:
    """The printed text of a value of ``kind``."""
    if kind == "estimate":
        return _g(float(value))
    if kind == "interval":
        low, high = value
        return f"[{_g(float(low))}, {_g(float(high))}]"
    if kind == "p_value":
        return _p(float(value))
    if kind == "p":
        return f"p {_p(float(value))}" if value < _P_FLOOR else f"p = {_p(float(value))}"
    if kind == "constant":
        return f"{float(value):.3g}"
    if kind == "bound":
        return f"{float(value):,.15g}"
    if kind == "power":
        return f"{float(value):.2f}" if value >= 0.1 else f"{float(value):.3f}"
    if kind == "hash":
        return str(value)[:12]
    if kind == "count":
        return _count(value)
    if kind == "percent":
        return _percent(float(value))
    if kind == "percent_interval":
        low, high = value
        return f"[{_percent(float(low))}, {_percent(float(high))}]"
    if kind == "level":
        return f"{float(value):.0%}"
    if kind == "ratio":
        return f"{float(value):.2f}"
    if kind == "agreement":
        return f"{float(value):.2f}"
    if kind == "time":
        return _time(str(value))
    return str(value)


# -- the builders -------------------------------------------------------------------------------


def _estimate_facts(
    facts: Facts, prefix: str, claim: str, estimate: Mapping[str, Any], at: str
) -> None:
    facts.add(f"{prefix}.estimate", estimate.get("value"), "estimate", f"{at}/value", claim=claim)
    if estimate.get("ci_low") is not None and estimate.get("ci_high") is not None:
        facts.add(
            f"{prefix}.interval",
            [estimate["ci_low"], estimate["ci_high"]],
            "interval",
            [f"{at}/ci_low", f"{at}/ci_high"],
            claim=claim,
        )
    if estimate.get("ci90_low") is not None and estimate.get("ci90_high") is not None:
        facts.add(
            f"{prefix}.interval90",
            [estimate["ci90_low"], estimate["ci90_high"]],
            "interval",
            [f"{at}/ci90_low", f"{at}/ci90_high"],
            claim=claim,
        )
    if estimate.get("p_value") is not None:
        facts.add(f"{prefix}.p_value", estimate["p_value"], "p_value", f"{at}/p_value", claim=claim)
        facts.add(f"{prefix}.p", estimate["p_value"], "p", f"{at}/p_value", claim=claim)
    facts.add(f"{prefix}.n", estimate.get("n_used"), "count", f"{at}/n_used", claim=claim)


def _hypothesis_facts(facts: Facts, plan: AnalysisPlan, bundle: EvidenceBundle) -> None:
    results = {r["experiment_id"]: (i, r) for i, r in enumerate(bundle.confirmatory_results)}
    verdicts = {v["experiment_id"]: (i, v) for i, v in enumerate(bundle.verdicts)}
    for h_index, hypothesis in enumerate(plan.hypotheses):
        hid = hypothesis["id"]
        experiment_id = hypothesis["program"]["experiment_id"]
        rule = hypothesis.get("decision_rule") or {}
        at_rule = f"plan:/hypotheses/{h_index}/decision_rule"
        facts.add(f"{hid}.sesoi", rule.get("sesoi"), "constant", f"{at_rule}/sesoi")
        facts.add(f"{hid}.alpha", rule.get("alpha"), "constant", f"{at_rule}/alpha")
        for f_index, population in enumerate(hypothesis["program"].get("population") or []):
            at = f"plan:/hypotheses/{h_index}/program/population/{f_index}"
            for side in ("min", "max"):
                facts.add(
                    f"{hid}.population.{f_index}.{side}",
                    population.get(side),
                    "bound",
                    f"{at}/{side}",
                )
        if experiment_id in results:
            r_index, result = results[experiment_id]
            at = f"bundle:/confirmatory_results/{r_index}"
            if result.get("estimate"):
                _estimate_facts(facts, hid, hid, result["estimate"], f"{at}/estimate")
                _percent_difference(facts, hid, hypothesis, result["estimate"], f"{at}/estimate")
            facts.add(
                f"{hid}.permutation_p",
                result.get("permutation_p"),
                "p_value",
                f"{at}/permutation_p",
                claim=hid,
            )
            facts.add(f"{hid}.outcome_sd", result.get("outcome_sd"), "estimate", f"{at}/outcome_sd")
            floor = result.get("permutation_floor")
            if floor:
                facts.add(
                    f"{hid}.permutations",
                    round(1 / floor) - 1,
                    "count",
                    f"derived:1 / {at}/permutation_floor - 1",
                )
            for d_index, diagnostic in enumerate(result.get("diagnostics") or []):
                facts.add(
                    f"{hid}.diagnostic.{diagnostic['check']}",
                    diagnostic.get("value"),
                    "p_value" if diagnostic["check"] == "heteroscedasticity" else "estimate",
                    f"{at}/diagnostics/{d_index}/value",
                )
        if experiment_id in verdicts:
            v_index, verdict = verdicts[experiment_id]
            at = f"bundle:/verdicts/{v_index}"
            facts.add(
                f"{hid}.p_adjusted",
                verdict.get("p_adjusted"),
                "p_value",
                f"{at}/p_adjusted",
                claim=hid,
            )
            facts.add(f"{hid}.verdict", verdict.get("verdict"), "word", f"{at}/verdict", claim=hid)
        grade = (bundle.grade or {}).get(hid)
        if grade:
            facts.add(
                f"{hid}.grade", grade.get("grade"), "word", f"bundle:/grade/{hid}/grade", claim=hid
            )
        diagnosis = (plan.design_diagnosis.get("hypotheses") or {}).get(hid) or {}
        power = diagnosis.get("power") or {}
        at = f"plan:/design_diagnosis/hypotheses/{hid}/power"
        facts.add(f"{hid}.power", power.get("value"), "power", f"{at}/value")
        facts.add(f"{hid}.power_n", power.get("n"), "count", f"{at}/n")
        facts.add(f"{hid}.power_reps", power.get("reps"), "count", f"{at}/reps")
        at = f"plan:/design_diagnosis/hypotheses/{hid}"
        null = diagnosis.get("null") or {}
        facts.add(
            f"{hid}.false_positive_rate",
            null.get("false_positive_rate"),
            "power",
            f"{at}/null/false_positive_rate",
        )
        facts.add(
            f"{hid}.null_permutations", null.get("permutations"), "count", f"{at}/null/permutations"
        )
        planted = diagnosis.get("planted") or {}
        facts.add(f"{hid}.coverage", planted.get("coverage"), "power", f"{at}/planted/coverage")
        facts.add(f"{hid}.bias", planted.get("bias"), "estimate", f"{at}/planted/bias")


def _percent_difference(
    facts: Facts, hid: str, hypothesis: Mapping[str, Any], estimate: Mapping[str, Any], at: str
) -> None:
    """For an outcome on the log scale: the coefficient as a percent difference, exp(b) - 1."""
    transforms = hypothesis["program"].get("transforms") or []
    outcome = set(hypothesis["program"].get("outcome") or [])
    logged = any(
        t.get("kind") == "log" and outcome & set(t.get("variables") or []) for t in transforms
    )
    if not logged or estimate.get("value") is None:
        return
    facts.add(
        f"{hid}.percent",
        math.expm1(estimate["value"]),
        "percent",
        f"derived:exp({hid}.estimate) - 1 from {at}/value",
        claim=hid,
    )
    if estimate.get("ci_low") is not None and estimate.get("ci_high") is not None:
        facts.add(
            f"{hid}.percent_interval",
            [math.expm1(estimate["ci_low"]), math.expm1(estimate["ci_high"])],
            "percent_interval",
            f"derived:exp({hid}.interval) - 1 from {at}/ci_low and {at}/ci_high",
            claim=hid,
        )


def _robustness_facts(facts: Facts, bundle: EvidenceBundle) -> None:
    verdicts = {v["experiment_id"]: (i, v) for i, v in enumerate(bundle.verdicts)}
    for index, entry in enumerate(bundle.robustness):
        at = f"bundle:/robustness/{index}"
        kind = entry.get("kind")
        if kind == "confounding_evalue":
            hid = entry["hypothesis_id"]
            facts.add(f"{hid}.evalue", entry.get("point"), "ratio", f"{at}/point", claim=hid)
            facts.add(
                f"{hid}.evalue_interval",
                entry.get("interval"),
                "ratio",
                f"{at}/interval",
                claim=hid,
            )
            facts.add(f"{hid}.d", entry.get("d"), "estimate", f"{at}/d", claim=hid)
            continue
        if kind == "missing_data":
            experiment_id = entry["experiment_id"]
            for variable, info in sorted((entry.get("variables") or {}).items()):
                facts.add(
                    f"{experiment_id}.missing.{variable}",
                    info.get("missing"),
                    "count",
                    f"{at}/variables/{variable}/missing",
                )
            continue
        experiment_id = entry.get("experiment_id")
        estimate = entry.get("estimate")
        if not experiment_id or not estimate:
            continue
        _estimate_facts(facts, experiment_id, experiment_id, estimate, f"{at}/estimate")
        if experiment_id in verdicts:
            v_index, verdict = verdicts[experiment_id]
            facts.add(
                f"{experiment_id}.verdict",
                verdict.get("verdict"),
                "word",
                f"bundle:/verdicts/{v_index}/verdict",
                claim=experiment_id,
            )


def _flow_facts(facts: Facts, bundle: EvidenceBundle) -> None:
    for f_index, figure in enumerate(bundle.tables_and_figures):
        if figure.get("chart_key") != "flow_diagram":
            continue
        programs = (figure.get("data") or {}).get("programs") or {}
        for experiment_id, steps in programs.items():
            at = f"bundle:/tables_and_figures/{f_index}/data/programs/{experiment_id}"
            for s_index, step in enumerate(steps):
                facts.add(
                    f"{experiment_id}.rows.{s_index}",
                    step.get("rows"),
                    "count",
                    f"{at}/{s_index}/rows",
                )
                if s_index:
                    before, after = steps[s_index - 1].get("rows"), step.get("rows")
                    if isinstance(before, int) and isinstance(after, int):
                        facts.add(
                            f"{experiment_id}.excluded.{s_index}",
                            before - after,
                            "count",
                            f"derived:{experiment_id}.rows.{s_index - 1} - "
                            f"{experiment_id}.rows.{s_index}",
                        )
        break


def _exploration_facts(facts: Facts, bundle: EvidenceBundle) -> None:
    facts.add("explore.procedures", len(bundle.tried_ledger), "count", "bundle:/tried_ledger")
    surprises = sum(1 for entry in bundle.tried_ledger if entry.get("surprise"))
    facts.add(
        "explore.surprises", surprises, "count", "derived:count of surprise in bundle:/tried_ledger"
    )
    for index, entry in enumerate(bundle.tried_ledger):
        at = f"bundle:/tried_ledger/{index}"
        claim = entry.get("candidate")
        for name in ("signal", "noise_bar"):
            facts.add(
                f"explore.{index}.{name}", entry.get(name), "estimate", f"{at}/{name}", claim=claim
            )
        for name in ("levels_tried", "rows_used"):
            facts.add(f"explore.{index}.{name}", entry.get(name), "count", f"{at}/{name}")
        best = entry.get("best_cell") or {}
        facts.add(f"explore.{index}.best_n", best.get("n"), "count", f"{at}/best_cell/n")
        facts.add(
            f"explore.{index}.permutations",
            (entry.get("arguments") or {}).get("permutations"),
            "count",
            f"{at}/arguments/permutations",
        )
        facts.add(
            f"explore.{index}.interaction",
            best.get("interaction"),
            "estimate",
            f"{at}/best_cell/interaction",
            claim=claim,
        )
    for index, candidate in enumerate(bundle.candidates):
        result = (candidate.details or {}).get("result") or {}
        estimate = result.get("estimate")
        cid = (candidate.details or {}).get("experiment_id") or f"candidate-{index}"
        if estimate:
            _estimate_facts(
                facts, cid, cid, estimate, f"bundle:/candidates/{index}/details/result/estimate"
            )


def _data_facts(facts: Facts, snapshot: DatasetSnapshot, plan: AnalysisPlan) -> None:
    for index, source in enumerate(snapshot.sources):
        prefix = "data" if source.get("role") == "primary" else source.get("id", f"source{index}")
        facts.add(f"{prefix}.rows", source.get("rows"), "count", f"snapshot:/sources/{index}/rows")
        facts.add(
            f"{prefix}.columns",
            source.get("columns"),
            "count",
            f"snapshot:/sources/{index}/columns",
        )
    for part, rows in sorted((snapshot.split.get("parts") or {}).items()):
        facts.add(f"split.{part}", rows, "count", f"snapshot:/split/parts/{part}")
    for part, share in sorted((snapshot.split.get("fractions") or {}).items()):
        facts.add(f"split.{part}_share", share, "percent", f"snapshot:/split/fractions/{part}")
    facts.add(
        "alpha", plan.family_structure.get("alpha"), "constant", "plan:/family_structure/alpha"
    )
    facts.add(
        "hypotheses.count", len(plan.hypotheses), "count", "derived:count of plan:/hypotheses"
    )


def _literature_facts(facts: Facts, base: LiteratureBase) -> None:
    flow = base.prisma_flow or {}
    for name in ("identified", "duplicates_removed", "screened", "excluded", "included"):
        facts.add(f"lit.{name}", flow.get(name), "count", f"literature:/prisma_flow/{name}")
    for reason, count in sorted((flow.get("excluded_by_reason") or {}).items()):
        facts.add(
            f"lit.excluded.{reason}",
            count,
            "count",
            f"literature:/prisma_flow/excluded_by_reason/{reason}",
        )
    facts.add("lit.kappa", base.screening_agreement, "agreement", "literature:/screening_agreement")
    facts.add(
        "lit.searches", len(base.search_log), "count", "derived:count of literature:/search_log"
    )
    for c_index, card in enumerate(base.evidence_cards):
        for e_index, effect in enumerate(card.get("effects") or []):
            at = f"literature:/evidence_cards/{c_index}/effects/{e_index}"
            prefix = f"lit.{card['card_id']}.effect{e_index + 1}"
            facts.add(f"{prefix}.value", effect.get("value"), "estimate", f"{at}/value")
            if effect.get("ci_low") is not None and effect.get("ci_high") is not None:
                facts.add(
                    f"{prefix}.interval",
                    [effect["ci_low"], effect["ci_high"]],
                    "interval",
                    [f"{at}/ci_low", f"{at}/ci_high"],
                )


def build_facts(
    bundle: EvidenceBundle,
    plan: AnalysisPlan,
    snapshot: DatasetSnapshot,
    base: LiteratureBase,
    lock_at: str,
    models: Mapping[str, str] | None = None,
) -> dict[str, Fact]:
    """``models`` names the model of each role of this run (stage, review, vision)."""
    facts = Facts()
    for role, name in sorted((models or {}).items()):
        facts.add(f"model.{role}", name, "word", f"run:/models/{role}/model")
    facts.add("ci_level", CI_LEVEL, "level", "registry:CI_LEVEL")
    facts.add("ci90_level", _INTERVAL_90, "level", "registry:ci90")
    _data_facts(facts, snapshot, plan)
    _hypothesis_facts(facts, plan, bundle)
    _robustness_facts(facts, bundle)
    _flow_facts(facts, bundle)
    _exploration_facts(facts, bundle)
    _literature_facts(facts, base)
    facts.add("lock.at", lock_at, "time", "lock:/locked_at")
    unseal = next(
        ((i, e) for i, e in enumerate(bundle.envelope_log) if e.get("kind") == "unseal"), None
    )
    if unseal is not None:
        index, entry = unseal
        facts.add(
            "unseal.at",
            entry.get("unsealed_at"),
            "time",
            f"bundle:/envelope_log/{index}/unsealed_at",
        )
        facts.add(
            "unseal.last_confirmatory_at",
            entry.get("last_confirmatory_at"),
            "time",
            f"bundle:/envelope_log/{index}/last_confirmatory_at",
        )
    for index, entry in enumerate(bundle.envelope_log):
        at = f"bundle:/envelope_log/{index}"
        for name in ("result_sha256", "answer_sha256"):
            facts.add(f"envelope.{index}.{name}", entry.get(name), "hash", f"{at}/{name}")
        facts.add(f"envelope.{index}.at", entry.get("received_at"), "time", f"{at}/received_at")
    _replication_facts(facts, bundle, snapshot)
    return facts.by_id


def _replication_facts(facts: Facts, bundle: EvidenceBundle, snapshot: DatasetSnapshot) -> None:
    package = bundle.replication_package or {}
    lock = package.get("lock") or {}
    for name in ("spec_hash", "program_hash", "golden_outputs_hash", "split_digest"):
        facts.add(
            f"lock.{name}", lock.get(name), "hash", f"bundle:/replication_package/lock/{name}"
        )
    for role, digest in sorted((package.get("file_sha256") or {}).items()):
        facts.add(
            f"{role}.sha256", digest, "hash", f"bundle:/replication_package/file_sha256/{role}"
        )
    for name, version in sorted((package.get("library_versions") or {}).items()):
        facts.add(
            f"lib.{name}",
            version,
            "version",
            f"bundle:/replication_package/library_versions/{name}",
        )
    replicator = bundle.replicator_report or {}
    facts.add(
        "replicator.entries",
        len(replicator.get("entries") or []),
        "count",
        "derived:count of bundle:/replicator_report/entries",
    )
    facts.add(
        "replicator.equal",
        sum(1 for e in replicator.get("entries") or [] if e.get("equal")),
        "count",
        "derived:count of equal in bundle:/replicator_report/entries",
    )
    facts.add(
        "seed.base",
        (package.get("seeds") or {}).get("base"),
        "word",
        "bundle:/replication_package/seeds/base",
    )


#: A year in prose, a date or a year field: not a run of digits inside a hash, a DOI or a number.
_YEAR_TEXT = re.compile(r"(?<![\w./,-])(?:19|20)\d{2}(?![\w%/]|[.,]\d)")
#: A range of years ("2019-2024"): its second year follows a dash, so it is matched as a range.
_YEAR_RANGE = re.compile(
    r"(?<![\w./,-])(?:19|20)\d{2}\s*[-\u2013]\s*((?:19|20)\d{2})(?![\w%/]|[.,]\d)"
)


def known_years(*objects: Any) -> list[str]:
    """Every year the study's records hold (a survey edition, a card's year, a date): the only
    years a model's text may type. Years come from text and from fields named for a year, never
    from a count that happens to look like one."""
    found: set[str] = set()

    def walk(value: Any, key: str = "") -> None:
        if isinstance(value, Mapping):
            for k, v in value.items():
                walk(v, str(k))
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v, key)
        elif isinstance(value, str):
            found.update(_YEAR_TEXT.findall(value))
            found.update(_YEAR_RANGE.findall(value))
        elif isinstance(value, int) and not isinstance(value, bool) and "year" in key.lower():
            found.update(_YEAR_TEXT.findall(str(value)))

    walk(list(objects))
    return sorted(found)


def used(texts: Iterable[str]) -> set[str]:
    """The fact ids the texts reference."""
    return {t.value for text in texts for t in tokens(text) if t.kind == "ref"}


def resolve(pointer: str, objects: Mapping[str, Any]) -> Any:
    """The value a ``<object>:/a/b/0`` pointer names; ``KeyError`` when it names nothing."""
    name, _, path = pointer.partition(":")
    value = objects[name]
    for part in [p for p in path.split("/") if p]:
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value
