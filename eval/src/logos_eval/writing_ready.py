"""Is a saved result package ready for the writing stage? Runs the pure, model-free functions the
writing stage runs first on a package and prints a pass, warn or fail for each part.

It reads ``<out>/objects/platform.experiment_result.v1.json`` of a saved run, offline unless
``--online`` is given, and writes ``<out>/writing_ready.json``. Exit 0 only when no part fails.
It is a tool for a person: it sits in no test tier.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx
from logos_contract import PLATFORM_EXPERIMENT_RESULT, Reference
from logos_contract.artifacts import ExperimentResultPackage, check_result_package
from logos_contract.artifacts.hypothesis import EvidenceArtifact
from logos_writing import desk, frame
from logos_writing.evidence import build_evidence
from logos_writing.sources import Source, assign_keys, resolve
from logos_writing.steps import data_report, intake
from logos_writing.steps import evidence as evidence_step
from pydantic import ValidationError

from logos_eval.e2e import OBJECTS_DIR, schema_filename

PASS, WARN, FAIL = "pass", "warn", "fail"
UNKNOWN_LITERAL = "not established"
NUMBER = (int, float)


def _offline(url: str, params: dict[str, str]) -> httpx.Response:
    """An answer no source can give, so every lookup stays unresolved and nothing is invented."""
    return httpx.Response(404, request=httpx.Request("GET", url))


def _part(name: str, status: str, detail: Any) -> dict[str, Any]:
    return {"check": name, "status": status, "detail": detail}


def _guarded(name: str, make: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """A function of the writing stage that raises on this package is itself a failure."""
    try:
        return make()
    except Exception as exc:  # noqa: BLE001 - the report names what broke, whatever it was
        return _part(name, FAIL, f"raised {type(exc).__name__}: {exc}")


def _figures(pkg: ExperimentResultPackage) -> dict[str, Any]:
    rows = []
    for f in pkg.figures:
        if f.chart == "table":
            drawn, why = False, "a table chart is not drawn"
        elif f.chart == "interval":
            bad = [
                i
                for i, r in enumerate(f.rows)
                if not all(isinstance(r.get(k), NUMBER) for k in ("estimate", "ci_low", "ci_high"))
            ]
            drawn, why = not bad and bool(f.rows), f"rows without all three numbers: {bad}"
        else:
            drawn, why = bool(f.rows), ""
        rows.append(
            {
                "figure_id": f.figure_id,
                "chart": f.chart,
                "rows": len(f.rows),
                "drawable": drawn,
                "why_not": "" if drawn else why,
            }
        )
    drawable = [r for r in rows if r["drawable"]]
    status = PASS if drawable else FAIL
    return _part("figures", status, {"figures": rows, "drawable": len(drawable)})


def _typed_claim(pkg: ExperimentResultPackage) -> dict[str, Any]:
    findings = list(getattr(pkg.results, "findings", []) or [])
    accepted = list(getattr(pkg.results, "claim_acceptances", []) or [])
    main = [h.hypothesis_id for h in pkg.protocol.specification.hypotheses]
    have = {f.hypothesis_id for f in findings}
    lacking = [h for h in main if h not in have]
    detail = {
        "findings": len(findings),
        "claim_acceptances": len(accepted),
        "without_finding": lacking,
    }
    return _part("typed_claim", WARN if lacking or not findings else PASS, detail)


def _unknown_fields(pkg: ExperimentResultPackage) -> dict[str, Any]:
    found = []
    for i, d in enumerate(pkg.provenance.data):
        for key, value in d.model_dump(mode="json").items():
            if value == UNKNOWN_LITERAL:
                found.append(f"provenance.data[{i}].{key}")
    return _part("unknown_data_fields", WARN if found else PASS, found)


def _cards(cards: EvidenceArtifact | None) -> dict[str, Any]:
    if cards is None:
        return _part("cards", WARN, "no --cards file: literature cards not read")
    rows = [(bool(c.doi), bool(c.url)) for c in cards.cards]
    neither = [c.card_id for c in cards.cards if not c.doi and not c.url]
    detail = {
        "cards": len(rows),
        "with_doi": sum(d for d, _ in rows),
        "with_url": sum(u for _, u in rows),
        "with_neither": neither,
    }
    return _part("cards", WARN if neither else PASS, detail)


def _sources(cards: EvidenceArtifact | None, online: bool) -> tuple[list[Source], dict[str, Any]]:
    """Resolve each card as the intake step does; the case's own references are not in a saved
    package, so only cards are looked up."""
    fetch = _offline
    if online:
        fetch = _live()
    found: list[Source] = []
    for card in cards.cards if cards else []:
        ref = Reference(
            citation=card.doi or card.url or card.title, note=f"Literature card {card.card_id}"
        )
        found.append(resolve(ref, fetch).model_copy(update={"card_id": card.card_id}))
    found = assign_keys(found)
    states = {s.status for s in found}
    return found, _part(
        "sources",
        PASS if found and states == {"verified"} else WARN,
        {"online": online, "by_status": {s: sum(x.status == s for x in found) for s in states}},
    )


def _live():
    from logos_writing.sources import http_fetch

    return http_fetch(httpx.Client(timeout=20, follow_redirects=True))


def report(
    pkg_raw: Any, cards: EvidenceArtifact | None = None, online: bool = False
) -> list[dict[str, Any]]:
    try:
        pkg = ExperimentResultPackage.model_validate(pkg_raw)
    except ValidationError as exc:
        why = f"does not match the contract ({exc.error_count()} errors)"
        return [_part("contract", FAIL, why)]
    parts = [_part("contract", PASS, "validates")]
    problems = check_result_package(pkg)
    parts.append(_part("check_result_package", FAIL if problems else PASS, problems))
    parts.append(_part("status", FAIL if pkg.status == "blocked" else PASS, pkg.status))
    parts.append(_guarded("figures", lambda: _figures(pkg)))
    parts.append(_guarded("typed_claim", lambda: _typed_claim(pkg)))
    parts.append(_guarded("unknown_data_fields", lambda: _unknown_fields(pkg)))
    parts.append(_cards(cards))
    sources: list[Source] = []

    def look() -> dict[str, Any]:
        nonlocal sources
        sources, part = _sources(cards, online)
        return part

    parts.append(_guarded("sources", look))
    evidence = None
    try:
        evidence = build_evidence(pkg)
    except Exception as exc:  # noqa: BLE001
        parts.append(_part("build_evidence", FAIL, f"raised {type(exc).__name__}: {exc}"))

    def missing() -> dict[str, Any]:
        items = [m.item for m in pkg.quality.validation.missing_items]
        return _part("missing_items", FAIL if items else PASS, items)

    parts.append(_guarded("missing_items", missing))
    if evidence is not None:
        parts.append(
            _part(
                "build_evidence",
                PASS,
                {"judgements": len(evidence.judgements), "obligations": len(evidence.obligations)},
            )
        )

        def not_ok() -> dict[str, Any]:
            rows = [c for c in intake.package_checks(pkg, evidence, sources) if c["status"] != "ok"]
            return _part("package_checks", WARN if rows else PASS, rows)

        parts.append(_guarded("package_checks", not_ok))
        parts.append(
            _guarded(
                "intake_issues", lambda: _part("intake_issues", WARN, intake.issues(pkg, sources))
            )
        )
        parts.append(
            _guarded(
                "link_chain",
                lambda: _part("link_chain", PASS, data_report.link_chain(pkg, evidence)),
            )
        )
    parts.append(_guarded("recompute", lambda: _recompute(pkg)))
    parts.append(
        _guarded(
            "essential_gaps",
            lambda: _gaps(pkg),
        )
    )
    parts.append(_guarded("profile", lambda: _profile(pkg, cards)))
    return parts


def _gaps(pkg: ExperimentResultPackage) -> dict[str, Any]:
    rows = [e.as_json() for e in desk.essential_gaps(pkg)]
    return _part("essential_gaps", WARN if rows else PASS, rows)


def _recompute(pkg: ExperimentResultPackage) -> dict[str, Any]:
    checks = evidence_step.recompute(pkg)
    bad = [c for c in checks if not c["match"]]
    return _part("recompute", FAIL if bad else PASS, {"checked": len(checks), "mismatches": bad})


def _profile(pkg: ExperimentResultPackage, cards: EvidenceArtifact | None) -> dict[str, Any]:
    cite_only = sum(1 for c in cards.cards if not c.abstract) if cards else 0
    derived = frame.derive_profile(pkg, cite_only)
    return _part("profile", PASS, {"facts": derived.facts, "why": derived.why})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, type=Path, help="the saved run folder")
    parser.add_argument("--cards", type=Path, help="a hypothesis.evidence/v1 json file")
    parser.add_argument("--online", action="store_true", help="look the cards up for real")
    args = parser.parse_args(argv)
    package = args.out / OBJECTS_DIR / schema_filename(PLATFORM_EXPERIMENT_RESULT)
    if not package.is_file():
        print(f"no experiment result package under {args.out}")
        return 2
    raw = json.loads(package.read_text(encoding="utf-8"))
    cards = None
    if args.cards:
        cards = EvidenceArtifact.model_validate_json(args.cards.read_text(encoding="utf-8"))
    parts = report(raw, cards, args.online)
    (args.out / "writing_ready.json").write_text(
        json.dumps(parts, indent=2, default=str), encoding="utf-8"
    )
    for p in parts:
        detail = p["detail"]
        short = detail if isinstance(detail, str) else json.dumps(detail, default=str)[:160]
        print(f"{p['status'].upper():4}  {p['check']:22} {short}")
    failed = [p["check"] for p in parts if p["status"] == FAIL]
    print("READY" if not failed else f"NOT READY: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
