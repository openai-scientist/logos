"""The paper's argument as Toulmin cards (Toulmin 1958), one per hypothesis, kept as an AIF graph.

Code fills what the records hold: the claim is the conclusion the locked rule reached on the
rows the claim rests on; the grounds are the result and the papers behind the hypothesis; the
qualifier is the study's level, its claim and its population; the rebuttals are the rival
explanations the plan named and the limitations the package carries. The warrant, why the grounds
lead to the claim, is the one part a model proposes and the researcher accepts. The cards are the
outline each section is written from; nothing grades prose against them.

The AIF graph (Chesñevar et al. 2006) keeps the same cards as information nodes (I) joined by
inference (RA) and conflict (CA) nodes, so a sentence of the paper can be traced to the card it
argues and a reader can export the argument."""

from __future__ import annotations

from typing import Any

Json = dict[str, Any]


def cards(found: Json) -> list[Json]:
    """One card per hypothesis a plan tests, the ones that got no result among them."""
    by_h = {d.get("hypothesis"): d for d in found.get("designs") or []}
    stated = {h["id"]: h for h in found.get("hypotheses") or []}
    out = []
    for member, claim in (found.get("claims") or {}).items():
        design = by_h.get(member) or {}
        h = stated.get(member) or {}
        used = [r for c in claim["comparisons"] for r in found["results"]
                if r["id"] == c["result"]]  # fmt: skip
        qualifier = [
            # the level a plan aimed at is not reached by a result nobody has
            f"level: {claim.get('level') or ('none, no result' if not used else 'not said')}",
            f"claim: {design.get('claim')}",
            f"population: {design.get('population')}",
        ]
        if design.get("power_at_smallest_difference") is not None:
            power = design["power_at_smallest_difference"]
            qualifier.append(f"power at the smallest difference: {power}")
        qualifier += [f"holds only if: {c}" for c in claim.get("holds_only_if") or []]
        rebuttals = [{"kind": "rival", "text": r} for r in design.get("rivals") or [] if r]
        rebuttals += [
            {"kind": "limitation", "id": x["id"], "text": x["text"]}
            for x in found.get("limitations") or []
            if not x["hypotheses"] or member in x["hypotheses"]
        ]
        out.append({
            "id": member,
            "claim": {"conclusion": claim["conclusion"], "answer": claim["answer"],
                      "text": _text(claim), "comparisons": claim["comparisons"],
                      "prepared": {r["id"]: r.get("plan_says") for r in used}},
            "grounds": {"results": [r["id"] for r in found.get("results") or []
                                    if r.get("hypothesis") == member],
                        "papers": h.get("grounds") or []},
            "warrant": None,
            "qualifier": qualifier,
            "rebuttals": rebuttals,
            "hypothesis": h.get("statement") or design.get("question"),
        })  # fmt: skip
    return out


def _text(claim: Json) -> str:
    """The claim in one line: what the rule concluded, each comparison apart where they differ,
    and why the final check gave no number where it was run and gave none."""
    if claim["no_final_check"]:
        return (f"{_text({**claim, 'no_final_check': None})} "
                f"(The final check gave no number: {claim['no_final_check']})")  # fmt: skip
    if not claim["comparisons"]:
        return f"No result: {claim['why_no_result']}"
    if not claim["disagree"]:
        return str(claim["rule_says"] or claim["conclusion"]
                   or claim["why_no_result"] or "The rule reached no conclusion")  # fmt: skip
    return "The comparisons disagree. " + "; ".join(
        f"{c['result']}: {c['rule_says'] or 'no conclusion'} ({c['conclusion']})"
        for c in claim["comparisons"]
    )


def with_warrants(found_cards: list[Json], warrants: dict[str, str]) -> list[Json]:
    """The cards with the warrant the model proposed for each, where it gave one."""
    return [{**c, "warrant": (warrants.get(c["id"]) or "").strip() or None} for c in found_cards]


def aif(found_cards: list[Json]) -> Json:
    """The cards as an AIF graph: I-nodes for claims, grounds, warrants and rebuttals; RA-nodes
    for the inference from grounds and warrant to the claim; CA-nodes for each rebuttal."""
    nodes: list[Json] = []
    edges: list[Json] = []
    for c in found_cards:
        claim = f"{c['id']}:claim"
        nodes.append({"id": claim, "type": "I", "text": c["claim"]["text"]})
        ra = f"{c['id']}:RA"
        nodes.append({"id": ra, "type": "RA", "text": "default inference"})
        edges.append({"from": ra, "to": claim})
        for g in c["grounds"]["results"] + c["grounds"]["papers"]:
            nodes.append({"id": f"{c['id']}:{g}", "type": "I", "text": g})
            edges.append({"from": f"{c['id']}:{g}", "to": ra})
        if c.get("warrant"):
            nodes.append({"id": f"{c['id']}:warrant", "type": "I", "text": c["warrant"]})
            edges.append({"from": f"{c['id']}:warrant", "to": ra})
        for i, r in enumerate(c["rebuttals"], start=1):
            ca = f"{c['id']}:CA{i}"
            nodes.append({"id": f"{c['id']}:rebuttal{i}", "type": "I", "text": r["text"]})
            nodes.append({"id": ca, "type": "CA", "text": r["kind"]})
            edges += [{"from": f"{c['id']}:rebuttal{i}", "to": ca}, {"from": ca, "to": claim}]
    return {"format": "AIF", "nodes": nodes, "edges": edges}
