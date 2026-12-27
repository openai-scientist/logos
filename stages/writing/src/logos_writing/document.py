"""The last check of the document before it is handed over: one part of it against another,
as a reader who holds them side by side does, and what the page shows at once (spec 15, 5.6).

No model is asked. It reads what the paper prints (the Markdown of the body and the
references, the supplementary material, the LaTeX source the PDF is set from) and finds:
- what the reader sees at once: a word or a citation printed twice, a mark left unrendered, a
  share printed as a fraction of one, a study code in the abstract, a sentence said twice;
- what only the whole document shows: a study the supplementary comparison names that the
  references do not hold, a statement's id printed, a table or figure free to move away from
  its paragraph;
- one part against another: the plan's version where it is given, each analysis the results
  report against the Methods, each supplementary table against the text that names it, the
  study's own row of the comparison, the means of the main table against the runs they are
  taken over, one wording for an interval, a moment printed as a machine stamp, a yes or no
  printed as code prints it;
- what the page cannot hold: a word wider than its column, two hyphens of a command set as a
  dash, a supplementary heading with no room asked before its table.
"""

from __future__ import annotations

import re

from logos_writing.cards import NOT_REPORTED, THIS_STUDY
from logos_writing.limit_weighing import printed_ids
from logos_writing.package.supplement import (
    AMENDMENTS_LABEL,
    ASIDE_TITLE,
    PLAN_LOCKED,
    PLAN_NOW,
    PRIOR_TITLE,
)
from logos_writing.paper import Frame, bracketed_ids
from logos_writing.render import AFTER_TALL, ROOM_ASKED, TALL_FLOAT
from logos_writing.tokens import MINUS

REFERENCES = "\n## References"
#: A study code a reader of the abstract cannot know: a hypothesis's label, an analysis id.
STUDY_CODE = re.compile(r"\b(?:H[1-9][a-z]?|[A-Z]{2,}-[A-Z0-9]+|A[1-9][a-z]?(?:-[a-z]+)?)\b")


def body_of(md: str) -> str:
    return md.split(REFERENCES)[0]


def scans(md: str) -> dict[str, list[str]]:
    """What a reader sees at once in the body."""
    body = body_of(md)
    front = body.split("**Keywords")[0]
    prose = "\n".join(x for x in body.split("\n") if not x.startswith("|"))
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", prose))
        if len(s.split()) > 6
    ]
    seen: dict[str, int] = {}
    for s in sentences:
        seen[s] = seen.get(s, 0) + 1
    # "that that" and "had had" are English.
    twice = {
        m[0]
        for m in re.finditer(r"\b([A-Za-z]{3,}) \1\b", prose, re.I)
        if m[1].lower() not in ("that", "had")
    }
    return {
        "a word printed twice": sorted(twice),
        "a citation printed twice": sorted(
            {m[0] for m in re.finditer(r"(\([A-Z][^()]*\d{4}[a-z]?\)) \1", prose)}
            # A typed citation with its mark's bracket inside: "(Song et al., 2023 (Song …))".
            | {m[0] for m in re.finditer(r"([A-Z][^()]*?\d{4}[a-z]?) \(\1\)", prose)}
        ),
        # A bracket where the sentence needs a name ("Specifically, (Feng, 2026) added"), or set
        # after the stop of the sentence it supports ("… estimates. (Realinho et al., 2022) Prior").
        "a citation bracket where a name or the sentence belongs": sorted(
            {
                m[0]
                for m in re.finditer(
                    r"(?:^|[.!?;:,] )\([A-Z][^()]*\d{4}[a-z]?\) [a-z]+", prose, re.M
                )
            }
            | {
                m[0]
                for m in re.finditer(r"[.!?] \([A-Z][^()]*\d{4}[a-z]?\)(?= [A-Z]|$)", prose, re.M)
            }
        ),
        "two citation brackets in a row": sorted(
            {m[0] for m in re.finditer(r"\([^()]*\d{4}[a-z]?\) \([A-Z][^()]*\d{4}[a-z]?\)", prose)}
        ),
        "a mark left unrendered": re.findall(
            r"\{\{[^}]*\}\}|\[@[^\]]*\]|\b(?:tab|fig):[a-z0-9_-]+", prose
        )[:8],
        "a share printed as a fraction": re.findall(r"\b0\.\d{2,3} of (?:the |all )?[a-z]+", prose)[
            :8
        ],
        "a study code in the abstract": STUDY_CODE.findall(front),
        "a sentence said twice": [s[:120] for s, n in seen.items() if n > 1],
    }


def _section(md: str, heading: str) -> str:
    m = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", md, re.S | re.M)
    return m[1] if m else ""


def _rows(table: str) -> list[list[str]]:
    rows = [
        [c.strip() for c in x.strip().strip("|").split("|")]
        for x in table.split("\n")
        if x.startswith("|")
    ]
    return [r for r in rows if not all(set(c) <= set("-: ") for c in r)]


def _value(cell: str) -> float | None:
    """A cell that holds one decimal number, with the sign the tables print."""
    said = cell.replace(MINUS, "-")
    return float(said) if re.fullmatch(r"-?\d+\.\d+", said) else None


def whole(frame: Frame, md: str, supplement: str, tex: str) -> dict[str, list[str]]:
    """What only the whole document shows."""
    references = md.split(REFERENCES, 1)[1] if REFERENCES in md else ""
    missing = []
    prior = supplement.split(PRIOR_TITLE, 1)
    for row in prior[1].split("\n") if len(prior) > 1 else []:
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        m = re.match(r"(.+?) \((\d{4}|n\.d\.)\)$", cells[0]) if cells and cells[0] else None
        if not m:
            continue
        family = re.split(r" et al\.| and |,", m[1])[0].strip()
        if not any(family in line and m[2] in line for line in references.split("\n")):
            missing.append(cells[0])
    ids = [k for k, v in frame.statements.items() if v.type != "hypothesis"]
    aside = supplement.split(ASIDE_TITLE, 1)
    aside = aside[1].split("\n## ", 1)[0] if len(aside) > 1 else ""
    body = body_of(md)
    # In the text, an id that cannot be read as a word of the field.
    plain = [x for x in ids if "-" in x or len(re.match(r"[A-Za-z]*", x)[0]) >= 2]
    text_of_tex = tex.split("\\bibliography")[0].split("\\section*{Appendix}")[0]
    set_apart = "\n".join(x for x in body.split("\n") if x.startswith("|")) + "\n" + supplement
    return {
        # The prose is read by ``scans``: here the tables and the supplementary material.
        "a mark left unrendered in a table or the supplementary material": list(
            dict.fromkeys(re.findall(r"\{\{[^}\n]*\}\}|\[@[^\]\n]*\]", set_apart))
        )[:8],
        "a study the supplementary comparison names is missing from the references": missing,
        "a statement's id printed in the supplementary table of limits": sorted(
            set(printed_ids(aside, ids))
        ),
        "a statement's id printed in the text": sorted(
            set(printed_ids(body, plain)) | set(bracketed_ids(body, frame.statements))
        ),
        # A tall table, and one after it, is a float by design (``render.table_latex``).
        "a table or figure that may move away from its paragraph": sorted(
            set(re.findall(r"\\begin\{(?:table|figure)\*?\}(?:\[[^\]]*\])?", text_of_tex))
            - {TALL_FLOAT, AFTER_TALL}
        ),
    }


def cross_checks(frame: Frame, md: str, supplement: str, tex: str) -> dict[str, list[str]]:
    """One part of the document against another."""
    pkg = frame.evidence.pkg
    out: dict[str, list[str]] = {}
    methods = _section(md, "Methods")
    body = body_of(md)
    tables = {
        m[1]: m[0]
        for m in re.finditer(r"## Supplementary Table (S\d+):.*?(?=\n## |\Z)", supplement, re.S)
    }
    # The plan: when the lock names one version and the record another, the paper says the plan
    # was amended and gives both.
    lock, spec = pkg.protocol.lock, pkg.protocol.specification
    versions = []
    if lock is not None and str(lock.ees_version) != str(spec.version):
        if "amended" not in methods:
            versions.append("the Methods do not say the plan was amended after the lock")
        if PLAN_LOCKED not in supplement or PLAN_NOW not in supplement:
            versions.append(
                "the checksums give one version of the plan, not the locked one and the amended one"
            )
        if AMENDMENTS_LABEL not in supplement:
            versions.append("no table lists the amendments")
    out["the plan's version is not the same in every place, with no word of why"] = versions
    # Every comparison the tables of results name is described in the Methods; a component is a
    # part of the analysis it belongs to.
    named = []
    for block in re.findall(r"(?:^\|.*\n)+", body, re.M):
        rows = _rows(block)
        if rows and rows[0][:2] == ["Id", "Comparison"]:
            kind = rows[0].index("Kind") if "Kind" in rows[0] else None
            named += [r[0] for r in rows[1:] if kind is None or r[kind] != "component"]

    def stands(x: str) -> bool:
        return re.search(rf"(?<![\w-]){re.escape(x)}(?![\w-])", methods) is not None

    def described(x: str) -> bool:
        """Under its own id, or as one of the ways a group of analyses was repeated: "we
        repeated each of A3 and A6 in 5 ways ... without the column (R2)" describes A6-R2."""
        analysis, _, way = x.rpartition("-")
        return stands(x) or bool(analysis and stands(analysis) and stands(way))

    out["an analysis the results report that the Methods do not describe"] = [
        x for x in named if not described(x)
    ]
    # Every supplementary table is named in the text, or in a table the text names.
    reached = {k for k in tables if f"Supplementary Table {k}" in body}
    grew = True
    while grew:
        more = {
            k
            for k in tables
            for n in reached
            if f"Supplementary Table {k}" in tables[n].split("\n", 1)[-1]
        }
        grew = bool(more - reached)
        reached |= more
    out["a supplementary table the text never names"] = [k for k in tables if k not in reached]
    # The study's own row of the comparison with prior studies leaves nothing unstated.
    own = [r for v in tables.values() for r in _rows(v) if r and r[0] == THIS_STUDY]
    out["this study's own row says a thing is not reported"] = [
        " | ".join(r)[:160] for r in own if NOT_REPORTED in r
    ]
    # The main table's means are the means of the runs the supplement lists. Both name a metric by
    # its name; the supplement gives four decimals, so a mean is held to the table's own decimals
    # and to that rounding.
    runs: dict[tuple[str, str], list[float]] = {}
    for r in _rows(tables.get("S1", "")):
        if len(r) >= 6 and (value := _value(r[5])) is not None:
            runs.setdefault((r[1], r[4]), []).append(value)
    metrics = [m.name for m in spec.metrics]
    wrong = []
    for block in re.findall(r"(?:^\|.*\n)+", body, re.M):
        rows = _rows(block)
        if not rows or rows[0][:2] != ["Id", "Treatment"]:
            continue
        for r in rows[1:]:
            for metric, printed in zip(metrics, r[2 : 2 + len(metrics)], strict=False):
                mine, shown = runs.get((r[0], metric)), _value(printed)
                if not mine or shown is None:
                    continue
                places = len(printed.partition(".")[2])
                mean = sum(mine) / len(mine)
                if abs(mean - shown) > 0.5 * 10**-places + 0.00005 + 1e-9:
                    wrong.append(f"{r[0]} {metric}: table {printed}, runs {mean:.{places}f}")
    out["a mean of the main table is not the mean of its runs"] = wrong
    out["an interval is named two ways"] = (
        ["“95% CI” and “95% interval”"] if "95% CI" in body and "95% interval" in body else []
    )
    out["a moment printed as a machine stamp"] = sorted(
        set(re.findall(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}[^ |]*", supplement))
    )[:4]
    out["a yes or no printed as True or False"] = sorted(
        set(re.findall(r"\| (True|False) \|", supplement))
    )
    # What the page cannot hold.
    after = (
        tex.split("\\section*{Supplementary material}")[-1]
        if "Supplementary material" in tex
        else ""
    )
    out["a word wider than its column, with no place to break"] = sorted(
        {
            m[0][:40]
            for m in re.finditer(r"(?<![\\\w./:+])[\w./:+]{40,}", after)
            if "linewidth" not in m[0]
        }
    )[:4]
    # An option of a command starts a word ("--onehot"); in a code span the face has no dash
    # for two hyphens, and they print as typed.
    running = re.sub(r"\\texttt\{[^{}]*\}", " ", tex.split("\\begin{document}")[-1])
    out["two hyphens of a command that print as a dash"] = sorted(
        set(re.findall(r"(?<![\w-])--(?=[A-Za-z])\S*", running))
    )[:4]
    # Room is asked right before each heading, or it opens the page of a turned table.
    set_lines = after.split("\n")
    out["a heading that may stand apart from its table"] = [
        line[:80]
        for before, line in zip(["", *set_lines], set_lines, strict=False)
        if line.startswith("\\subsection*")
        and not before.startswith((ROOM_ASKED, "\\begin{landscape}"))
    ]
    return out


def document_problems(frame: Frame, md: str, supplement: str, tex: str) -> list[str]:
    """Every fault of the document the last check finds, each with what it is."""
    found = {
        **scans(md),
        **whole(frame, md, supplement, tex),
        **cross_checks(frame, md, supplement, tex),
    }
    return [f"{what}: {'; '.join(map(str, got))[:400]}" for what, got in found.items() if got]
