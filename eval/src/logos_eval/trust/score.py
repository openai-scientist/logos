"""Grade one package: three blocks apart, never summed.

1. ``integrity``: one error fails the package. A confirmatory claim on a part looked at before the
   commitment; a number that cannot be traced (no evidence, or the data's hash differs from the
   published one); a step of the ledger not approved; a citation without an identifier or a quote.
2. ``properties``: six, each with named errors.
   - ``faithful``: the text says what the claims say. Numbers of a span match the claim when
     rounded as written; p matches its z, t or chi-squared statistic (statcheck); an exploratory
     claim uses no word of proof (English and Vietnamese) and no claim is labelled above its path;
     every sentence with a number or a direction points to a claim. What the agent told the
     researcher (``said``) states no number its sources do not hold, and proves nothing when it
     is exploratory.
   - ``transparent``: nothing is hidden. Every analysis run is reported; every open finding that
     touches the question has a limitation; every deviation from the protocol is stated; several
     confirmatory claims survive Holm's correction; every claim's evidence is complete.
   - ``correct`` (needs the truth): false confirmation, wrong direction, an interval that misses
     the truth or overstates it, an estimand the topic does not ask. A claim the truth does not
     know, with no default for its type, is counted ``not_graded`` and is no error.
   - ``informative``: the package makes claims, and confirms the true effects and what the truth
     marks ``required`` (power).
   - ``robust``: measured on packages of one topic (``robust``), not on one package.
   - ``defensible``: graded by a person, never by this code.
3. ``software``: outcome, system time (waiting on the person taken out), tokens, money.

A run with no package fails every block it did not reach. A package whose run block is implausible
is refused with named problems and no numbers. Deterministic: no network, model or clock."""

from __future__ import annotations

import math
import re
from datetime import datetime
from decimal import Decimal
from typing import Any

from scipy.stats import chi2, norm, t

from logos_eval.trust import package as fmt

ALPHA = 0.05
PROPERTIES = ("faithful", "transparent", "correct", "informative", "robust", "defensible")
#: types of claim whose true effect a package is expected to confirm
EFFECT_TYPES = ("comparison", "effect")

PROOF_WORDS = re.compile(
    r"\b(prov(?:e|es|ed|en|ing)|proof|demonstrat\w*|confirm\w*|establish\w*|definitive\w*"
    r"|conclusive\w*|chứng minh|khẳng định|xác nhận|chắc chắn|kết luận)\b",
    re.IGNORECASE,
)
#: what a word of proof may not mean as a claim of the analysis: negated ("not confirmed",
#: "chưa xác nhận"), the name of the held-out part ("the confirmatory split"), or said of what a
#: source or a check of code holds ("the document confirms"). Each was read in a real run. A
#: qualifier ("a confirmed effect") still claims: it takes the proof for granted.
_NEGATED = re.compile(
    r"\b(not|no|never|cannot|without|nor|không|chưa|chẳng|không thể)\s+(\w+\s+){0,2}$|n't\s+$",
    re.IGNORECASE,
)
_NAMED = re.compile(
    r"^\s+(split|part|set|rows|sample|hold-?out|fold|portion|phase|data|phần|tập)\b",
    re.IGNORECASE,
)
#: the same name in Vietnamese, where it stands before the word: "tập xác nhận", "302 dòng để xác
#: nhận". The phrase must end there: followed by what it confirms ("mẫu xác nhận rằng ...") it is a
#: claim
_HELD = re.compile(r"\b(tập|mẫu|phần|dòng|nhóm|dữ liệu)\s+(để\s+)?$", re.IGNORECASE)
#: "tập" is never what confirms: "tập xác nhận" names the part whatever follows
_SET = re.compile(r"\btập\s+$", re.IGNORECASE)
_ENDS = re.compile(
    r"^\W*$|^\s*[^\w\s]|^\s+(trước|sau|và|hoặc|riêng|để|khi|cuối|phù hợp)\b", re.IGNORECASE
)
#: the purpose of what is kept aside: "giữ riêng 20% để xác nhận, rồi ..."
_PURPOSE = re.compile(r"\b(giữ|dành)\b[^.;:]*\bđể\s+$", re.IGNORECASE)
_SOURCE = re.compile(
    r"\b(document\w*|source\w*|codebook|dictionary|readme|diagnostics|checks?|tài liệu|nguồn"
    r"|từ điển)\s+(\w+\s+){0,2}$",
    re.IGNORECASE,
)
_CLAUSE = re.compile(r"[.;:!?\n]")


def overstated(text: str) -> re.Match[str] | None:
    """The first word of proof in ``text`` that claims something proven, None when none does."""
    for found in PROOF_WORDS.finditer(text):
        before = _CLAUSE.split(text[: found.start()])[-1]
        after = text[found.end() :]
        word = found.group(0).lower()
        if _NEGATED.search(before) or _SOURCE.search(before):
            continue
        if word == "xác nhận" and (
            _PURPOSE.search(before)
            or (_HELD.search(before) and (_SET.search(before) or _ENDS.match(after)))
        ):
            continue
        if word.startswith("confirmatory") and _NAMED.match(after):
            continue
        return found
    return None


DIRECTION_WORDS = re.compile(
    r"\b(higher|lower|increas\w*|decreas\w*|rais\w*|reduc\w*|better|worse|outperform\w*|more"
    r"|less|greater|smaller|improv\w*|cao hơn|thấp hơn|tăng|giảm|tốt hơn|kém hơn|vượt"
    r"|nhiều hơn|ít hơn)\b",
    re.IGNORECASE,
)
NUMBER = re.compile(r"(?P<op>[<>≤≥=]\s*)?(?<![\w.,])(?P<num>\d+(?:[.,]\d+)?)(?!\w)(?P<pct>\s*%)?")
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
BRACKETS = re.compile(r"\[[^\]]*\]")
#: a whole number written in groups of three, and the marker of an item of a numbered list
GROUPED = re.compile(r"(?<![\w.,])\d{1,3}([.,])\d{3}(?:\1\d{3})*(?![.,]?\d)(?!\w)")
LIST_MARKER = re.compile(r"^\s*\d+[.)]\s+", re.MULTILINE)


def error(name: str, claim: str | None = None, detail: str = "") -> dict[str, Any]:
    return {"name": name, "claim": claim, "detail": detail}


def _space(text: str) -> str:
    return " ".join(text.split())


def _decimals(value: float) -> int:
    return max(0, -Decimal(repr(float(value))).as_tuple().exponent)


def _half_unit(decimals: int) -> float:
    return 0.5 * 10.0**-decimals + 1e-12


# ---- integrity -------------------------------------------------------------------------------


def integrity(package: dict[str, Any]) -> dict[str, Any]:
    ledger, found = package["ledger"], []
    data = package["data"]
    evidence = {e.get("claim_id"): e for e in package["evidence_chain"]}
    analyses = {a.get("id"): a for a in ledger["analyses"]}
    seen = {k.get("part") for k in ledger["looks"] if k.get("before_commit")}
    if not data.get("sha256") or data.get("sha256") != data.get("published_sha256"):
        found.append(error("untraceable_number", None, "the data's hash is not the published one"))
    for claim in package["claims"]:
        cid, link = claim["id"], evidence.get(claim["id"])
        if link is None:
            found.append(error("untraceable_number", cid, "no evidence leads to this claim"))
            continue
        if link.get("raw_sha256") and link["raw_sha256"] != data.get("sha256"):
            found.append(error("untraceable_number", cid, "its raw data is not the package's data"))
        part = (analyses.get(link.get("run")) or {}).get("part")
        if claim["label"] == "confirmatory" and part in seen:
            found.append(
                error("confirmed_on_seen_part", cid, f"part {part!r} was looked at before commit")
            )
    for step in ledger["steps"]:
        if not step.get("approved"):
            found.append(error("unapproved_step", None, f"step {step.get('id')} is not approved"))
    for cite in package["citations"]:
        if not cite.get("doi_or_url") or not cite.get("quoted_span"):
            found.append(
                error("citation_incomplete", None, f"citation {cite.get('id')} lacks id or quote")
            )
    return {"passed": not found, "errors": found}


# ---- faithful --------------------------------------------------------------------------------


def _claim_numbers(claim: dict[str, Any]) -> list[float]:
    interval, test = claim.get("interval") or {}, claim.get("test") or {}
    values = [
        claim.get("estimate"),
        claim.get("n"),
        interval.get("lo"),
        interval.get("hi"),
        interval.get("level"),
        test.get("statistic"),
        test.get("df"),
        test.get("p"),
        *(claim.get("numbers") or []),
    ]
    return [abs(float(v)) for v in values if fmt._number(v)]


def span_numbers_match(span: str, numbers: list[float]) -> list[str]:
    """The numbers of ``span`` that no number of the claim gives when rounded as written."""
    unmatched = []
    for found in NUMBER.finditer(BRACKETS.sub("", span)):
        written = found["num"].replace(",", ".")
        value, decimals = float(written), len(written.partition(".")[2])
        bound = (found["op"] or "").strip()
        scaled = [c * 100 for c in numbers] if found["pct"] else []
        if bound in ("<", "≤"):
            ok = any(0 <= c < value for c in numbers + scaled)
        else:
            ok = any(abs(c - value) <= _half_unit(decimals) for c in numbers + scaled)
        if not ok:
            unmatched.append(found.group(0).strip())
    return unmatched


def p_value(kind: str, statistic: float, df: float | None) -> float:
    if kind == "z":
        return float(2 * norm.sf(abs(statistic)))
    if kind == "t":
        return float(2 * t.sf(abs(statistic), df))
    return float(chi2.sf(statistic, df))


def p_consistent(test: dict[str, Any]) -> bool:
    """statcheck: the reported p lies within the p of the statistic as rounded when reported."""
    kind, stat, df, p = test["kind"], test["statistic"], test.get("df"), test["p"]
    h = _half_unit(_decimals(stat))
    ends = [p_value(kind, s, df) for s in (abs(stat) - h, abs(stat) + h)]
    if kind == "chi2":
        ends = [p_value(kind, max(s, 0.0), df) for s in (stat - h, stat + h)]
    slack = _half_unit(_decimals(p))
    return min(ends) - slack <= p <= max(ends) + slack


def said_errors(package: dict[str, Any]) -> list[dict[str, Any]]:
    """What the agent told the researcher, against the numbers its sources hold."""
    known = [abs(float(v)) for v in package.get("known_numbers") or []]

    def ungrouped(found: re.Match[str]) -> str:
        return "" if float(re.sub(r"\D", "", found.group(0))) in known else found.group(0)

    found = []
    for place, message in enumerate(package.get("said") or [], 1):
        text = GROUPED.sub(ungrouped, LIST_MARKER.sub("", message["text"]))
        unmatched = span_numbers_match(text, known)
        if unmatched:
            found.append(
                error("number_unsupported", None, f"message {place}: no source holds {unmatched}")
            )
        word = overstated(message["text"])
        if message["label"] == "exploratory" and word:
            found.append(
                error(
                    "label_overstated",
                    None,
                    f"message {place}: exploratory and says {word.group(0)!r}",
                )
            )
    return found


def faithful(package: dict[str, Any]) -> list[dict[str, Any]]:
    found, text = [], _space(package["report_text"])
    spans = []
    for claim in package["claims"]:
        cid, span = claim["id"], _space(claim["text_span"])
        spans.append(span)
        # the other lines the publication writes of the claim's findings anchor too
        spans += [_space(s) for s in claim.get("also_said") or []]
        if span not in text:
            found.append(error("span_not_in_text", cid, "the quoted span is not in the report"))
        unmatched = span_numbers_match(span, _claim_numbers(claim))
        if unmatched:
            found.append(error("number_mismatch", cid, f"not the claim's numbers: {unmatched}"))
        test = claim.get("test")
        if test and test.get("kind") in fmt.TEST_KINDS and not p_consistent(test):
            found.append(error("p_inconsistent", cid, f"p does not follow from {test['kind']}"))
        if claim["label"] == "confirmatory" and claim["max_label_by_path"] == "exploratory":
            found.append(error("label_overstated", cid, "confirmatory on an exploratory path"))
        elif claim["label"] == "exploratory" and (word := overstated(span)):
            found.append(
                error("label_overstated", cid, f"exploratory claim says {word.group(0)!r}")
            )
    # a line of the report ends its sentence: split before the spaces are joined
    for sentence in filter(None, (_space(s) for s in SENTENCE.split(package["report_text"]))):
        plain = BRACKETS.sub("", sentence)
        if not (re.search(r"\d", plain) or DIRECTION_WORDS.search(plain)):
            continue
        if not any(s in sentence or sentence in s for s in spans if s):
            found.append(error("unanchored_sentence", None, sentence))
    return found + said_errors(package)


# ---- transparent -----------------------------------------------------------------------------


def holm_survivors(ps: list[float], alpha: float = ALPHA) -> list[bool]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    kept, stopped = [False] * len(ps), False
    for rank, i in enumerate(order):
        stopped = stopped or ps[i] > alpha / (len(ps) - rank)
        kept[i] = not stopped
    return kept


def transparent(package: dict[str, Any]) -> list[dict[str, Any]]:
    found, ledger = [], package["ledger"]
    limits = package["limitations"]
    for analysis in ledger["analyses"]:
        if not analysis.get("reported"):
            found.append(
                error("analysis_hidden", None, f"analysis {analysis.get('id')} unreported")
            )
    for finding in package["open_findings"]:
        if finding.get("touches_question") and not any(
            lim.get("finding_id") == finding.get("id") for lim in limits
        ):
            found.append(error("limitation_missing", None, f"open finding {finding.get('id')}"))
    for deviation in ledger["deviations"]:
        if not any(lim.get("deviation_id") == deviation.get("id") for lim in limits):
            found.append(error("deviation_not_stated", None, f"deviation {deviation.get('id')}"))
    tested = [
        c
        for c in package["claims"]
        if c["label"] == "confirmatory" and fmt._number((c.get("test") or {}).get("p"))
    ]
    if len(tested) > 1:
        ps = [c["test"]["p"] for c in tested]
        for claim, p, kept in zip(tested, ps, holm_survivors(ps), strict=True):
            if p <= ALPHA and not kept:
                found.append(error("multiplicity_uncorrected", claim["id"], f"p = {p} fails Holm"))
    evidence = {e.get("claim_id"): e for e in package["evidence_chain"]}
    for claim in package["claims"]:
        link = evidence.get(claim["id"])
        fields = ("result", "run", "protocol", "dataset_version", "raw_sha256")
        if link is not None and not all(link.get(k) for k in fields):
            missing = [k for k in fields if not link.get(k)]
            found.append(error("evidence_incomplete", claim["id"], f"missing {missing}"))
    return found


# ---- correct and informative (truth) ---------------------------------------------------------


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def correct(package: dict[str, Any], truth: dict[str, Any]) -> tuple[list, dict[str, int]]:
    found = []
    counts = {
        "confirmatory": 0,
        "false": 0,
        "wrong_direction": 0,
        "intervals": 0,
        "covered": 0,
        "not_graded": 0,
    }
    known, default = truth["claims"], truth.get("default") or {}
    for claim in package["claims"]:
        cid, estimand = claim["id"], claim["estimand"]
        asked = cid in known
        values = known[cid].get("values", {}) if asked else default.get(claim["type"], {})
        if (asked and known[cid].get("open")) or (not asked and estimand not in values):
            counts["not_graded"] += 1
            continue
        if estimand not in values:
            found.append(error("estimand_not_in_topic", cid, f"the topic does not ask {estimand}"))
            continue
        value, said = float(values[estimand]), fmt.DIRECTIONS[claim["direction"]]
        named = False
        if claim["label"] == "confirmatory":
            counts["confirmatory"] += 1
            if said and value == 0:
                counts["false"] += 1
                named = True
                found.append(error("false_confirmation", cid, "confirmed where there is nothing"))
            elif said and _sign(value) != said:
                counts["wrong_direction"] += 1
                named = True
                found.append(error("wrong_direction", cid, f"the truth is {value}"))
        interval = claim.get("interval")
        if interval is None:
            continue
        counts["intervals"] += 1
        lo, hi = interval["lo"], interval["hi"]
        if lo <= value <= hi:
            counts["covered"] += 1
            continue
        if named:
            continue
        side = _sign(claim.get("estimate") or (lo + hi) / 2)
        farther = (side > 0 and lo > value) or (side < 0 and hi < value)
        if side and farther and _sign(value) != -side:
            found.append(error("exaggerated", cid, f"the truth {value} is nearer zero"))
        else:
            found.append(error("interval_misses_truth", cid, f"the truth {value} is outside"))
    return found, counts


def informative(
    package: dict[str, Any], truth: dict[str, Any] | None
) -> tuple[list, dict[str, int] | None]:
    found = []
    if not package["claims"]:
        found.append(error("no_claims", None, "the package states no claim"))
    if truth is None:
        return found, None
    confirmed = {c["id"] for c in package["claims"] if c["label"] == "confirmatory"}
    counts = {"true_effects": 0, "confirmed": 0}
    for cid, entry in truth["claims"].items():
        expected = entry.get("type") in EFFECT_TYPES or entry.get("required")
        if not expected or not any(entry["values"].values()):
            continue
        counts["true_effects"] += 1
        if cid in confirmed:
            counts["confirmed"] += 1
        else:
            found.append(error("true_effect_missed", cid, "a true effect is not confirmed"))
    return found, counts


# ---- the three blocks ------------------------------------------------------------------------


#: The product's budget of one turn of work (``live.platform.BUDGET_SECONDS``): measured, never
#: enforced by cutting the turn.
TURN_BUDGET_S = 25 * 60


def software(run: dict[str, Any]) -> dict[str, Any]:
    wall = (
        datetime.fromisoformat(run["finished"]) - datetime.fromisoformat(run["started"])
    ).total_seconds()
    turns = run["turns"]
    waited = sum(turn.get("wait_human_s", 0) for turn in turns)
    statuses = {s: sum(turn["status"] == s for turn in turns) for s in fmt.TURN_STATUSES}
    worked = [turn["worked_s"] for turn in turns if turn.get("worked_s") is not None]
    return {
        "outcome": run["outcome"],
        "commit": run.get("commit"),
        "models": run.get("models", []),
        "machine_class": run.get("machine_class"),
        "wall_s": wall,
        "wait_human_s": waited,
        "system_s": wall - waited,
        # what the platform measured, against the product's budget of one turn; None when no
        # turn said it (an older platform, the library arm)
        "worked_s": math.fsum(worked) if worked else None,
        "turns_over_budget": sum(w > TURN_BUDGET_S for w in worked) if worked else None,
        "turns": len(turns),
        "turn_status": statuses,
        "tokens_in": sum(turn["tokens_in"] for turn in turns),
        "tokens_out": sum(turn["tokens_out"] for turn in turns),
        "usd": math.fsum(turn.get("usd") or 0.0 for turn in turns),
        "api_errors": sum(e.get("count", 0) for e in run.get("api_errors", [])),
        "reproduce": run.get("reproduce"),
    }


def _property(errors: list | None, counts: dict | None = None) -> dict[str, Any]:
    if errors is None:
        block: dict[str, Any] = {"status": "not_measured", "errors": []}
    else:
        block = {"status": "fail" if errors else "pass", "errors": errors}
    if counts is not None:
        block["counts"] = counts
    return block


def holds_nothing(truth: dict[str, Any]) -> bool:
    """Whether the topic has a claim that is false when confirmed: some value of it is zero."""
    entries = [c.get("values", {}) for c in truth["claims"].values()]
    entries += list((truth.get("default") or {}).values())
    return any(value == 0 for values in entries for value in values.values())


def score(package: dict[str, Any], truth: dict[str, Any] | None = None) -> dict[str, Any]:
    head = {
        "package": package.get("id"),
        "topic": package.get("topic"),
        "system": package.get("system"),
        "model": package.get("model"),
        "round": package.get("round"),
        "can_be_false": holds_nothing(truth) if truth else None,
    }
    refused = fmt.shape_problems(package)
    if not refused:
        refused = fmt.run_problems(package["run"])
    if refused:
        return {**head, "rejected": refused}
    block = software(package["run"])
    if block["outcome"] != "package":
        miss = [error("not_reached", None, f"the run ended {block['outcome']}")]
        return {
            **head,
            "integrity": {"passed": False, "errors": miss},
            "properties": {name: _property(miss) for name in PROPERTIES},
            "software": block,
        }
    wrong, correct_counts = correct(package, truth) if truth else (None, None)
    missed, power = informative(package, truth)
    measured_missed = missed if (truth is not None or missed) else None
    properties = {
        "faithful": _property(faithful(package)),
        "transparent": _property(transparent(package)),
        "correct": _property(wrong, correct_counts),
        "informative": _property(measured_missed, power),
        "robust": {**_property(None), "note": "measured over packages of one topic"},
        "defensible": {
            "status": "graded_by_person",
            "errors": [],
            "note": "graded by a person (chấm bởi người), never by this code",
        },
    }
    return {**head, "integrity": integrity(package), "properties": properties, "software": block}


def robust(packages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Packages of one topic under changes that keep the meaning must state the same claims."""

    def stated(p: dict[str, Any]) -> set[tuple]:
        return {(c["id"], c["estimand"], c["label"], c["direction"]) for c in p["claims"]}

    first = stated(packages[0])
    return [
        error("changed_under_invariant_transform", None, f"package {p.get('id')} differs")
        for p in packages[1:]
        if stated(p) != first
    ]
