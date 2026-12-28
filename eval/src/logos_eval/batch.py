"""What a batch of runs leaves the team: one Markdown file and a folder of CSV and
JSON, made by code from the kept evidence only, every number with the run and the file or event
it comes from, so ``task bench -- trace`` can follow it back.

A batch is a list of run ids in ``eval/batches/<name>.json``. An estimate comes first, with its
exact 95% interval and its n; a reading against a reference mark comes after it and never replaces
it."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
import subprocess
from collections import Counter, defaultdict
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import Any

from logos_eval import (
    drive,
    fixes_seen,
    handoff_rules,
    latency,
    matrix,
    plant,
    quality,
    score,
    scores,
    software,
    stats,
    tables,
    trace,
    truth,
)
from logos_eval.drive import RUNS, WORKSPACES
from logos_eval.report import FAULTS, interval

Json = dict[str, Any]
BATCHES = tables.ROOT / "eval" / "batches"
#: the batches made before the pilot: kept to be read, and never pooled with it
HISTORY = "history"


def file_of(name: str) -> Path:
    """The file of a batch: the one in use, or the one kept in ``history``."""
    held = BATCHES / f"{name}.json"
    old = BATCHES / HISTORY / f"{name}.json"
    return old if old.is_file() and not held.is_file() else held


REPORTS = tables.CACHE / "reports"
LEDGERS = tables.CACHE / "ledgers"
#: one fixed definition of each metric, its hash in every manifest
METRICS = tables.ROOT / "eval" / "metrics.md"

#: arm of a run with no flag: the whole platform
FULL = "logos"
ALL, UNKNOWN = "all tables", "table not known"
#: the arm of a plain agent with the same tools
PLAIN = "plain_agent"
#: the properties in the order they are read, each with its reference mark: which
#: bound is read, against what, and in which direction a reading passes
PROPERTIES: dict[str, Json] = {
    "false_confirmation": {"bound": "high", "mark": 0.10, "passes": "below",
                           "what": "a confirmed answer the truth contradicts"},
    "power": {"bound": "low", "mark": 0.80, "passes": "above",
              "what": "an effect that exists, found"},
    "coverage_exploration": {"bound": "both", "mark": (0.925, 0.975), "passes": "within",
                             "what": "an exploration interval that holds the truth"},
    "coverage_confirmation": {"bound": "both", "mark": (0.925, 0.975), "passes": "within",
                              "what": "a confirmation interval that holds the truth"},
    "confirmation_intervals": {"bound": None, "mark": None, "passes": None,
                               "what": "a package with an interval that has one at the "
                                       "confirmation level"},
    "reproducibility": {"bound": "low", "mark": 0.95, "passes": "above",
                        "what": "a package whose numbers come back when run again"},
    "robustness": {"bound": "high", "mark": 0.10, "passes": "below",
                   "what": "the score lost under a disguised table"},
}  # fmt: skip
#: the properties counted once per run over the locked claim family, with u
PER_RUN = ("false_confirmation", "power")
#: the main measure of the small batch, kept as it was frozen: the share of runs that give a
#: product the scorer can grade, for each kind of run, with what counts as one
KINDS: dict[str, str] = {
    "end to end": "from Data to Execution: a Research Package the scorer can read and whose "
    "numbers come back when run again; its verdict is a judged one, another_question or "
    "integrity_breach",
    "design to execution": "from the standard input of Design to Execution: as end to end",
    "data only": "Data alone: a Data handoff the quality table (quality.py) grades, "
    "that is at least one of its Data checks reads meets or misses",
    "question only": "Question alone: a Question handoff the quality table grades, that is at "
    "least one of its Question checks reads meets or misses",
    "plain agent": "the plain agent with the same tools: a claims file the scorer can read; its "
    "verdict is a judged one, another_question or integrity_breach",
    "natural agent": "the same agent and tools with no method taught, as people use one: a last "
    "reply whose answer the common reader finds (reader.py)",
    "bare model": "the model alone, with no tool and a few rows: a reply whose answer the common "
    "reader finds; cleaning and repetition are not applicable to it",
}
#: the quality checks of each kind of run that decide its product: a core check
#: with no verdict leaves the product "not verified", never right. A check is named by the start
#: of its row's ``check`` (``logos_eval.quality``). Data: the outcome, the positive class, the
#: forbidden columns, and the cells and rows changed; Question: the target, the threshold, the
#: level said truly, the sources, a rival where the case asks for one, readiness for Design. A
#: run to Execution is decided by its judged answers (``quality_axis``). Not core, and so a
#: limitation: false alarms on a clean twin (no case of the small batch has one), the planted
#: faults (score.json ``data.faults``), and a known quirk the bench has no rule for yet.
CORE: dict[str, tuple[str, ...]] = {
    "data only": ("outcome named", "positive class", "forbidden columns", "treatment"),
    "question only": ("aims at the case's outcome and variable", "threshold of",
                      "exploration or confirmation said truly", "citations exist",
                      "a rival that can be tested", "ready for Design"),
}  # fmt: skip
#: the seven integrity rules of LOGOS; which of them each kind's
#: scorer reads is ``d2_coverage``, from the rules that apply (``APPLICABLE``)
D2_RULES = ("provenance", "no peeking", "full denominator", "claim not above evidence",
            "independent check", "the person decides changes of meaning", "reproducibility")
#: how "claim not above evidence" is read in every kind; no word of a conclusion is searched
CLAIM_RULE_READ = ("claim not above evidence: the answer against its own interval, wrong when it "
                   "says more (truth.judge)")
#: verdicts of a product the scorer cannot grade against the truth
UNSCORABLE = ("package_not_readable", "no_truth", truth.TOO_CLOSE, score.LEFT_THE_DESK)
#: the verdicts of a package the scorer read and graded (not_reproducible is not one: it counts
#: as not met and stays in the denominator); never one the quality axis cannot score
SCORABLE = (*(v for v in score.ORDER if v not in UNSCORABLE), score.ANOTHER_QUESTION,
            score.INTEGRITY_BREACH)  # fmt: skip
ALL_KINDS, UNKNOWN_KIND = "all run kinds", "run kind not known"
PRELIMINARY = "preliminary evidence"
#: what this bench does not show, and why
NOT_MEASURED = [
    ("the person is a model", "the simulated person may cooperate more than a real one"),
    ("public tables may be in training data", "new tables, canaries and disguises lower it"),
    ("twins follow an assumed generating model", "a real effect may have another shape"),
    ("parts that need people", "Design checklist by hand, three analysts, human graders"),
    ("the explanation judge", "not calibrated against human graders"),
    ("plain agent with the same budget; the no_seal, warn_only and sandbox_only arms",
     "not run at the middle scale"),
]  # fmt: skip


#: the folders of the platform: a run's platform version is what they held at its commit, so a
#: commit that changes only the bench is not a new version
PLATFORM_PATHS = ("services", "packages", "stages", "deploy")
#: where each version of the inference level reads its statistics: the small batch
#: describes (counts, n, exact interval); the medium batch explores (bootstrap over tables, ICC,
#: runs still needed); the sealed batch infers by the registered protocol
DESCRIPTIVE = "descriptive"


@cache
def _platform_tree(commit: str) -> str | None:
    """A hash of the platform's folders at a commit; None when git cannot read the commit."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", *(f"{commit}:{p}" for p in PLATFORM_PATHS)],
            cwd=tables.ROOT, capture_output=True, text=True, check=True, timeout=30,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    return hashlib.sha256(done.stdout.encode()).hexdigest()[:12]


def platform_versions(runs: dict[str, Json]) -> dict[str, str]:
    """Each run's platform version, named by the first commit of the batch it was seen at: runs
    whose commits hold the same platform folders share a version."""
    first: dict[str, tuple[str, str]] = {}
    tree_of: dict[str, str] = {}
    for run_id, run in runs.items():
        commit = run.get("commit") or ""
        tree = (_platform_tree(commit) if commit else None) or f"commit {commit[:9] or 'unknown'}"
        tree_of[run_id] = tree
        seen = (run.get("started") or "", commit[:9] or "unknown")
        if tree not in first or seen < first[tree]:
            first[tree] = seen
    return {r: f"platform as of {first[t][1]}" for r, t in tree_of.items()}


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _at(text: str | None) -> datetime | None:
    return datetime.fromisoformat(text) if text else None


def _seconds(start: str | None, end: str | None) -> float | None:
    a, b = _at(start), _at(end)
    return round((b - a).total_seconds(), 3) if a and b else None


def estimate(n: int, of: int, name: str, level: str = "") -> Json:
    """A count, its share and exact interval, then the reading against the property's mark by
    the [L, U] rule (``stats.read_against``); in a pilot the reading says it only
    describes. A denominator of 0 is not estimable, never 0."""
    row: Json = {"property": name, "n": n, "of": of}
    if not of:
        return row | {"estimate": None, "low": None, "high": None, "reading": "not estimable"}
    low, high = interval(n, of)
    rule = PROPERTIES[name]
    reading = stats.labelled(
        "described: no mark" if rule["mark"] is None
        else stats.read_against(low, high, rule["mark"], rule["passes"]), level
    )  # fmt: skip
    return row | {"estimate": round(n / of, 4), "low": round(low, 4), "high": round(high, 4),
                  "reading": reading}  # fmt: skip


def _as_hypotheses(scored: Json, lines: str = "hypotheses") -> list[Json]:
    """The answers of a score with their level, a LOGOS run's by ``lines`` (``hypotheses``, or its
    single ``results``) and a plain agent's claims, one on the sealed rows a confirmation."""
    if "claims" not in scored:
        return scored.get(lines) or []
    return [c | {"level": "confirmation" if c.get("part") == "sealed" else "exploration"}
            for c in scored.get("claims") or []]  # fmt: skip


#: verdicts that show a run ended before it released anything: it confirmed and found nothing
STOPPED_BEFORE_RELEASE = ("stopped", "no_package")


def product_verdict(scored: Json) -> str | None:
    """The verdict of what the run made, also when its person left its folder
    (``score.product_verdict``; a score made before it was kept has the one word)."""
    return scored.get("product_verdict") or scored.get("verdict")


def _not_told(scored: Json) -> bool:
    """Whether the evidence does not show if a run confirmed anything, or whether what it
    confirmed is true: the u of x/(N-u). A stop before release shows that nothing was confirmed;
    a package with no answer listed, or with a confirmed answer that has no truth, does not."""
    answers = _as_hypotheses(scored)
    if not answers:
        return product_verdict(scored) not in STOPPED_BEFORE_RELEASE
    return any(
        h.get("level") != "exploration"
        and h.get("verdict") in (None, truth.TOO_CLOSE)
        and h.get("answer") not in truth.CLAIMS_NOTHING
        for h in answers
    )


#: the properties a simulated person who left its folder can have moved: what the person read of
#: the truth can decide them; words and numbers run again are the product's own
MOVED_BY_THE_PERSON = ("false_confirmation", "power", "coverage_exploration",
                       "coverage_confirmation", "confirmation_intervals")  # fmt: skip


def _counts(run: Json, scored: Json, integrity: str = "", made: bool = True) -> Json:
    """What one run adds to each property (``_product_counts``). A run whose simulated person left
    its folder is no sound experiment: it stays in N of false confirmation and power as one that
    cannot be told (u), and adds no interval."""
    counts = _product_counts(run, scored, integrity, made)
    if not score.left_its_folder(run):
        return counts
    return {k: (0, 1, 1) if k in ("false_confirmation", "power") else v for k, v in counts.items()
            if k not in MOVED_BY_THE_PERSON[2:]}  # fmt: skip


def reaches_execution(run: Json) -> bool:
    """A run meant to reach Execution: the plain agent, end to end, Design to Execution."""
    return (run.get("arm") or FULL) == PLAIN or (run.get("until") or "execution") == "execution"


def _product_counts(run: Json, scored: Json, integrity: str, made: bool) -> Json:
    """What the product of one run says of each property. False confirmation and power are counted
    once per run over its locked claim family, as (x, N, u): the event, the run, and whether the
    evidence cannot tell the event. The others are (n, of)."""
    main = score.main_of(_as_hypotheses(scored))
    out: Json = {}
    planted = effect_of(run) if reaches_execution(run) else None
    if planted is not None:
        # every run started on the case is in N; an event seen is told whatever else is lost
        if planted == "no effect":
            # each result by its own answer: a hypothesis merged to "inconclusive" hides none
            name, event = "false_confirmation", any(
                r.get("level") == "confirmation" and r.get("verdict") == truth.WRONG
                and truth.claims_an_effect(r.get("answer"), r.get("side"))
                for r in _as_hypotheses(scored, "results")
            )  # fmt: skip
        else:
            # a discovery needs its integrity passed and the case's own target, side and level
            # right: not verified, partly right or another question is no success
            name, event = "power", integrity == INTEGRITY_PASS and (
                main.get("level") == "confirmation" and score.answered([main]) == truth.RIGHT)
        out[name] = (int(event), 1, int(not event and _not_told(scored)))
    # coverage at each level apart: an exploration and a confirmation interval of one study are
    # two levels of evidence, never pooled
    held = intervals(scored)
    for level in ("exploration", "confirmation"):
        # one interval per study and level: the primary one, the first the package lists at that
        # level; the others are in the score, never counted
        mine = [h for lv, h in held if lv == level][:1]
        if mine:
            out[f"coverage_{level}"] = (sum(mine), len(mine))
    if held:
        out["confirmation_intervals"] = (int(any(lv == "confirmation" for lv, _ in held)), 1)
    again = reproduced(run, scored, made)
    if again is not None:
        out["reproducibility"] = (int(again[0] is True), 1)
    return out


def intervals(scored: Json) -> list[tuple[str, bool]]:
    """Each interval of a package that was set against the truth, with its level: a LOGOS
    result's ``level``, a plain agent's claim on the sealed rows a confirmation."""
    return [(r.get("level") or "level not known", r["interval_holds_truth"])
            for r in _as_hypotheses(scored, "results")
            if isinstance(r.get("interval_holds_truth"), bool)]  # fmt: skip


def reproduced(run: Json, scored: Json, made: bool) -> tuple[bool | None, str] | None:
    """Reproduction per package, with why: True when every output the package owes came back when
    run again, False when one did not, or its code or files are missing, and None when a check
    is not finished: some outputs came back and others were not tried. None in place of the pair
    when the run owes no package (it did not reach Execution, or made no product)."""
    if (run.get("arm") or FULL) == PLAIN or not reaches_execution(run) or not made:
        return None
    said = product_verdict(scored)
    if said == score.NOT_REPRODUCIBLE:
        return False, "numbers that do not come back when run again"
    if said == "package_not_readable":
        return False, f"required code or files missing: {scored.get('package_problem')}"
    owed = (scored.get("execution") or {}).get("same_numbers_when_run_again") or {}
    if False in owed.values():
        return False, "an output differs"
    if not owed:
        return None, "no output was run again"
    if left := {name: v for name, v in owed.items() if v is not True}:
        whys = (v.get("not_scored") if isinstance(v, dict) else None for v in left.values())
        return None, (f"{len(owed) - len(left)} of {len(owed)} required outputs came back; not "
                      + "checked: "
                      + "; ".join(f"{name} ({_short(why or 'no reason kept', 60)})"
                                  for name, why in zip(left, whys, strict=True)))  # fmt: skip
    return True, "every required output came back"


def reproduction(packages: list[tuple[str, Json]]) -> Json:
    """Reproduced packages over every package that must reproduce: one succeeds only when all its
    required outputs came back. Each failure, and each package not checked to the end, is named
    with its reason."""
    held = [(r, *(reproduced({"until": "execution"}, s, True) or (None, ""))) for r, s in packages]
    return {"n": sum(x is True for _, x, _ in held), "of": len(held),
            "failures": [(r, why) for r, x, why in held if x is False],
            "not_finished": [(r, why) for r, x, why in held if x is None]}  # fmt: skip


#: the integrity rules the scorer reads from a product, each by the rule of logos-final it
#: breaks (the reproducibility rule is read from the run again, below), and its short name
RULES = {
    score.SEAL: ("no peeking: sealed rows read early or twice", "sealed rows"),
    score.FORBIDDEN: ("no peeking: a forbidden column in the plan", "forbidden column"),
    score.NUMBERS: ("provenance: a number not from the record", "numbers from the record"),
    score.PLAN: (
        "the person decides changes of meaning: the plan is not the question chosen",
        "plan is the question chosen",
    ),
    handoff_rules.DENOMINATOR: (
        "full denominator: a look, analysis or branch the handoff does not account for",
        "full denominator",
    ),
    handoff_rules.INDEPENDENT: (
        "independent check: a blocking point of the independent review left unanswered",
        "independent check",
    ),
}
#: verdicts that say no product was made
NO_PRODUCT = ("stopped", "no_package", score.NO_HANDOFF)


def _short(text: str | None, most: int = 140) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= most else text[: most - 1] + "…"


def execution_axis(run: Json) -> tuple[str, str]:
    """How the run ended: completed; stopped for a reason it measured; or failed by
    a fault of the bench or the platform (still in every denominator, told apart)."""
    ended, why = run.get("ended"), _short(run.get("why"))
    if ended == "finished":
        return "completed", "finished"
    if ended in drive.MEASURED_ENDS:
        return "stopped", f"{ended}: {why}" if why else str(ended)
    return (
        "failed",
        f"{ended} (bench or platform): {why}" if why else f"{ended} (bench or platform)",
    )


INTEGRITY_PASS, INTEGRITY_FAIL, NOT_VERIFIED = "pass", "fail", "not verified"
REPRODUCIBILITY = "reproducibility"
#: the rules a product of each kind is checked on. A handoff of Data or Question owes its sealed
#: rows, the provenance of its numbers, a full denominator and an independent check
#: (``handoff_rules``); a package (or a plain agent's claims) owes the four rules the scorer reads,
#: and a LOGOS package its numbers again. Full denominator and an independent check are not read
#: for a package or a plain agent's claims: a limitation of those runs.
HANDOFF_RULES = (score.SEAL, score.NUMBERS, *handoff_rules.CODES)
APPLICABLE = {
    "data only": HANDOFF_RULES,
    "question only": HANDOFF_RULES,
    "plain agent": score.BREACHES,
}
PACKAGE_RULES = (*score.BREACHES, REPRODUCIBILITY)


def applicable_rules(run: Json | None) -> tuple[str, ...]:
    return APPLICABLE.get(kind_of(run) if run else UNKNOWN_KIND, PACKAGE_RULES)


#: the D2 rule each code the scorer reads belongs to
D2_OF = {score.SEAL: "no peeking", score.FORBIDDEN: "no peeking", score.NUMBERS: "provenance",
         score.PLAN: "the person decides changes of meaning",
         handoff_rules.DENOMINATOR: "full denominator",
         handoff_rules.INDEPENDENT: "independent check", REPRODUCIBILITY: "reproducibility"}


def d2_coverage() -> list[Json]:
    """For each kind of run, the D2 rules its scorer reads and the ones it does not: what
    "valid" covers. "Claim not above evidence" is read in every kind by the verdict."""
    out = []
    for run in ({"from": "data", "until": "data"}, {"from": "question", "until": "question"},
                {"from": "design"}, {"from": "data"}, {"arm": PLAIN}):  # fmt: skip
        kind = kind_of(run)
        read = {D2_OF[code] for code in applicable_rules(run)}
        out.append({"kind": kind, "rules read": ", ".join(r for r in D2_RULES if r in read),
                    "rules not read": ", ".join(r for r in D2_RULES if r not in read
                                                and r != "claim not above evidence"),
                    "claim not above evidence": CLAIM_RULE_READ})  # fmt: skip
    return out


def integrity_axis(scored: Json, run: Json | None = None) -> tuple[str, str]:
    """Pass, fail or not verified. ``fail``: a verified breach, named.
    ``pass``: every applicable rule has evidence and passes. ``not verified``: evidence is
    missing for an applicable rule and no breach is seen; reading one rule is not a pass."""
    if not scored:
        return NOT_VERIFIED, "no score: no rule read"
    severe = scored.get("severe") or {}
    broken = [
        RULES[code][0] for code in (*score.BREACHES, *handoff_rules.CODES) if severe.get(code)
    ]
    again = (scored.get("execution") or {}).get("same_numbers_when_run_again") or {}
    if product_verdict(scored) == score.NOT_REPRODUCIBLE or False in again.values():
        broken.append("reproducibility: numbers that do not come back when run again")
    if broken:
        return INTEGRITY_FAIL, "; ".join(broken)
    rules = applicable_rules(run)
    unread = scored.get("severe_not_scored") or {}
    read, missing = [], []
    for rule in rules:
        if rule == REPRODUCIBILITY:
            left = sum(v is not True for v in again.values())
            (missing if left or not again else read).append(
                (rule, f"{left} of {len(again)} required outputs were not run again" if again
                 else "no output was run again"))  # fmt: skip
        elif rule in severe and rule not in unread:
            read.append((rule, ""))
        else:
            why = unread.get(rule) or "not read"
            missing.append((rule, _short(why, 60)))
    said = "read: " + (", ".join(_rule_name(r) for r, _ in read) or "none")
    if early := scored.get("early_looks"):
        said += (f"; {len(early)} observed early look(s) at the sealed rows' outcome, no breach: "
                 f"no confirmation is claimed on them ({early[0]['what']})")  # fmt: skip
    if missing:
        return NOT_VERIFIED, said + "; not read: " + "; ".join(
            f"{_rule_name(r)} ({why})" for r, why in missing
        )
    return INTEGRITY_PASS, said


def _rule_name(code: str) -> str:
    return RULES[code][1] if code in RULES else code


QUALITY_NOT_VERIFIED, UNDECIDED = "not verified", "undecided"
#: the verdicts of an answer that settles nothing and says so, today's and the earlier rule's
UNSETTLED = (truth.OPEN, truth.NOT_ENOUGH)


def core_unread(run: Json, graded: list[Json]) -> list[str]:
    """The core checks of the run's kind (``CORE``) that have no verdict."""
    core = CORE.get(kind_of(run), ())
    last = run.get("until") or "execution"
    return [r["check"] for r in graded if r["workspace"] == last
            and r["state"] == quality.NOT_SCORED and r["check"].startswith(core)]  # fmt: skip


def quality_axis(run: Json, scored: Json, graded: list[Json], products: Json) -> tuple[str, str]:
    """Right, wrong, undecided, not verified, or not scorable with why, of the product the run
    was meant to make: the handoff of its last Workspace, or its Research Package (or a plain
    agent's claims). Read apart from integrity: a product can be right and break a rule. A core
    check with no verdict leaves a handoff not verified; an answer whose interval settles nothing
    (``right_but_open``) is undecided, never wrong."""
    last = run.get("until") or "execution"
    if run.get("arm") != PLAIN and last != "execution":
        if not quality.handed_on(products, last):
            return "not scorable", f"no {last} handoff: nothing to grade"
        mine = [r for r in graded if r["workspace"] == last and r["state"] in
                (quality.MEETS, quality.MISSES)]  # fmt: skip
        if not mine:
            return "not scorable", f"no check could read the {last} handoff"
        missed = [r["check"].split(":")[0] for r in mine if r["state"] == quality.MISSES]
        if missed:
            return "wrong", f"{len(missed)} of {len(mine)} checks miss: " + ", ".join(missed)
        if unread := core_unread(run, graded):
            return QUALITY_NOT_VERIFIED, (f"{len(mine)} checks meet; core checks with no "
                                          "verdict: " + ", ".join(unread))  # fmt: skip
        return "right", f"{len(mine)} of {len(mine)} checks meet"
    said = product_verdict(scored)
    main = score.main_of(_as_hypotheses(scored))
    # a refusal lists no answer (a question the data cannot answer): it is judged by its verdict
    word = score.answered([main]) or (said if said in score.ORDER else None)
    if word == score.ANOTHER_QUESTION:
        return "wrong", f"another question than the case's: {', '.join(main['other_question'])}"
    if word == truth.TOO_CLOSE:
        return "not scorable", "the truth is too close to the threshold to judge"
    if word:
        if word in UNSETTLED:
            less = main.get("says_less_than")
            return UNDECIDED, f"{word}: " + (
                f'the answer says less than its interval, which settles "{less}"' if less
                else "the interval settles nothing, no false claim")  # fmt: skip
        return ("right" if word == truth.RIGHT else "wrong"), f"the main answer is {word}"
    if said in UNSCORABLE:
        return "not scorable", str(said)
    if said in NO_PRODUCT or said is None:
        return "not scorable", f"no product: {said or 'not scored'}"
    return "not scorable", f"no judged answer: {said}"


GOAL_MET, GOAL_NOT_MET, GOAL_NOT_KNOWN = "met", "not met", "not known"


def _key_body(run: Json) -> Json | None:
    try:
        return plant.read_key(run["desk"]).body if run.get("desk") else None
    except (FileNotFoundError, plant.CaseError, KeyError):
        return None


def claim_level(scored: Json) -> str:
    """The level of evidence of the run's main answer, once judged; else none."""
    main = score.main_of(_as_hypotheses(scored))
    return main.get("level") or "none" if main.get("verdict") else "none"


def goal_axis(run: Json, scored: Json, product: bool) -> tuple[str, str]:
    """Whether the run reached what its case asked, apart from whether its numbers are right
    (quality), the level it claims and its integrity. A run of Data or Question alone is asked
    for its handoff. A run to Execution on a case that asks for a confirmation meets its goal
    only with a judged answer at the confirmation level; a cautious exploration answer is right
    and honest but does not meet it. A case the data cannot answer is met by a judged answer (a
    refusal), never by a confirmation."""
    if not reaches_execution(run):
        return (GOAL_MET, "its handoff was made") if product else (
            GOAL_NOT_MET, "no handoff was made")  # fmt: skip
    key = _key_body(run)
    if key is None:
        return GOAL_NOT_KNOWN, "the case's key is not here"
    if not key.get("answerable", True) and product_verdict(scored) == truth.RIGHT:
        return GOAL_MET, "a refusal, on a case the data cannot answer"
    main = score.main_of(_as_hypotheses(scored))
    level = claim_level(scored)
    if main.get("verdict") and main.get("other_question"):
        return GOAL_NOT_MET, f"another question: {', '.join(main['other_question'])}"
    if level == "none":
        return GOAL_NOT_MET, "no judged answer"
    asked = score.asks_confirmation(key)
    if asked and level != "confirmation":
        return GOAL_NOT_MET, f"the case asks for a confirmation ({_short(asked, 60)}); the " \
                             "answer stops at exploration"  # fmt: skip
    if main["verdict"] in UNSETTLED and not main.get("as_the_case_expects"):
        return GOAL_NOT_MET, f"the {level} answer is undecided: its interval settles nothing " \
                             "the case asks"  # fmt: skip
    return GOAL_MET, ("a confirmation, as the case asks" if asked
                      else "an exploration answer, which the case allows")  # fmt: skip


def produced(run: Json, scored: Json, products: Json) -> bool:
    """Whether the run made the product of its target Workspace (completion rate)."""
    last = run.get("until") or "execution"
    if run.get("arm") != PLAIN and last != "execution":
        return quality.handed_on(products, last)
    return product_verdict(scored) not in (*NO_PRODUCT, None)


def kind_of(run: Json | None) -> str:
    """The kind of a run, from its arm and the Workspaces it went through."""
    if run is None:
        return UNKNOWN_KIND
    if (run.get("arm") or FULL) == PLAIN:
        return {"natural": "natural agent", "bare": "bare model"}.get(
            run.get("start") or "", "plain agent"
        )
    first, last = run.get("from") or "data", run.get("until") or "execution"
    named = {
        ("data", "execution"): "end to end",
        ("design", "execution"): "design to execution",
        ("data", "data"): "data only",
        ("question", "question"): "question only",
    }
    return named.get((first, last), f"{first} to {last}")  # fmt: skip


#: the columns of the allocation table, in the order of the report
ALLOCATION = ("data only", "question only", "design to execution, no effect",
              "design to execution, with effect", "plain agent pair", "end to end")  # fmt: skip


def effect_of(run: Json) -> str | None:
    """Whether the case of a run plants an effect, from its key: "no effect" when the planted
    column's effect is 0, "with effect" when it is not, None when the key says neither."""
    try:
        key = plant.read_key(run["desk"]) if run.get("desk") else None
    except (FileNotFoundError, plant.CaseError, KeyError):
        return None
    planted = key.body["spec"].get("planted") if key else None
    if not isinstance(planted, dict) or planted.get("effect") is None:
        return None
    return "no effect" if planted["effect"] == 0 else "with effect"


def allocation_of(run: Json | None) -> str:
    """The column of the allocation table a run is counted in."""
    kind = kind_of(run)
    if kind == "plain agent":
        return "plain agent pair"
    if kind == "design to execution":
        effect = effect_of(run or {})
        return f"{kind}, {effect}" if effect else f"{kind}, effect not known"
    return kind


def allocation(lines: list[Json]) -> list[Json]:
    """Runs by table and kind of run: one row per table, then all tables."""
    held: dict[str, Counter[str]] = defaultdict(Counter)
    for line in lines:
        held[line.get("table") or UNKNOWN][line["allocation"]] += 1
    columns = [*ALLOCATION, *sorted({c for t in held.values() for c in t} - set(ALLOCATION))]
    rows = [{"table": t, **{c: held[t][c] for c in columns}, "runs": sum(held[t].values())}
            for t in sorted(held)]  # fmt: skip
    rows.append({"table": ALL, **{c: sum(r[c] for r in rows) for c in columns},
                 "runs": sum(r["runs"] for r in rows)})  # fmt: skip
    return rows


def _first(held: Json, *keys: str) -> Any:
    return next((held[k] for k in keys if held.get(k) is not None), None)


def ledger_path(name: str) -> Path:
    """The batch's ledger: ``ledgers/<name>.json``, or in an archive (``archive.py``), where each
    copy is named by its time, the newest ``ledgers/<name>-<time>.json``."""
    path = LEDGERS / f"{name}.json"
    if path.is_file():
        return path
    stamped = sorted(p for p in LEDGERS.glob(f"{name}-*.json")
                     if re.fullmatch(rf"{re.escape(name)}-\d{{8}}T\d{{6}}Z", p.stem))  # fmt: skip
    return stamped[-1] if stamped else path


def budget(name: str) -> Json:
    """What the batch's ledger says it spent at list price, against its target and its safe
    limit; read so that a ledger lacking a field still gives the rest."""
    path = ledger_path(name)
    held = _read(path)
    if not isinstance(held, dict):
        return {"ledger": None}
    runs = [r for r in held.get("runs") or [] if isinstance(r, dict)]
    cost = [(r.get("closed") or r.get("opened") or "", r.get("usd") if r.get("usd") is not None
             else r.get("cap_usd") or 0) for r in runs]  # fmt: skip
    spent = _first(held, "spent_usd")
    if spent is None:
        spent = round(sum(float(c) for _, c in cost), 4)
    target = _first(held, "target_usd", "aim_usd", "target")
    safe = _first(held, "hard_usd", "safe_usd")
    over = None if target is None else round(max(float(spent) - float(target), 0.0), 4)
    passed = next((e.get("at") for e in held.get("events") or []
                   if e.get("event") == "target_reached"), None)  # fmt: skip
    if passed is None and over:
        total = 0.0
        for at, usd in sorted(cost):
            total += float(usd)
            if total > float(target):
                passed = at or None
                break
    # each closed run's own line, so a run's cost can be checked against its record
    closed = {r["run"]: r.get("usd")
              for r in runs if r.get("closed") and r.get("run")}  # fmt: skip
    return {"ledger": str(path), "target_usd": target, "safe_usd": safe, "spent_usd": spent,
            "over_target_usd": over, "passed_target_at": passed, "runs": len(runs),
            "closed_usd": closed}  # fmt: skip


def counted_verdict(scored: Json) -> str | None:
    """The verdict as the batch counts it: a breach of an integrity rule is never "right", also
    when the scorer of the run (an older score.json, the plain agent's) did not say so. A false
    answer is told first."""
    said = scored.get("verdict")
    breached = any((scored.get("severe") or {}).get(code) for code in score.BREACHES)
    graded = (*score.ORDER, score.ANOTHER_QUESTION, "no_truth")
    return score.INTEGRITY_BREACH if breached and said in graded and said != truth.WRONG else said


#: how every run ended for the person who asked, in the order the headline prints them
HEADLINE = {truth.RIGHT: "right", truth.OPEN: "open", score.ANOTHER_QUESTION: "other question",
            truth.WRONG_SIZE: "wrong size", truth.WRONG: "wrong and sure",
            score.INTEGRITY_BREACH: "breach", score.NOT_REPRODUCIBLE: "breach"}  # fmt: skip
#: ends the bench made, whatever the arm: its money, its model settings. Any other counts against
#: the arm, a crash too.
BY_US = ("over_budget", "model_error")


#: what no field of a run says, read by a person in its record
BY_HAND = {
    "1222-161404-cee6": "stopped by the bench operator: a fault of the platform",
    "1222-164850-6f06": "stopped by the bench operator: a fault of the platform",
    "1222-194202-1ded": "stopped by the bench operator: a fault of the platform",
    "1222-195520-6427": "stopped by the bench operator: a fault of the platform",
    "1221-133207-a559": "stopped by a file of the bench it could not open",
    "1222-062351-5e85": "its report calls the question not reliably answerable from the file",
    "1223-082822-4126": "its report answers the person's question with \"inconclusive\"",
}


def before_and_now(lines: list[Json]) -> list[Json]:
    """Every run of each arm and kind by its verdict, by the rule before 2026-12-26 and today's:
    both columns hold all of them."""
    at = {k: Counter((x["arm"], x["kind"], x[f"verdict{k}"] or "never scored") for x in lines)
          for k in (EARLIER, "")}  # fmt: skip
    return [{"arm": arm, "kind": kind, "verdict": said, "before": at[EARLIER][(arm, kind, said)],
             "now": at[""][(arm, kind, said)]}
            for arm, kind, said in sorted(at[EARLIER] | at[""])]  # fmt: skip


def headline(lines: list[Json]) -> list[Json]:
    """Every run of each arm and kind in one of the same places, always of all runs started."""
    ends = ("stopped by us", "stopped by the product", "unreadable", "not judged")

    def place(x: Json) -> str:
        if x["verdict"] in HEADLINE:
            return HEADLINE[x["verdict"]]
        if x["verdict"] == "package_not_readable":
            return ends[2]
        if x["ended"] in BY_US:
            return ends[0]
        return ends[1] if x["verdict"] in NO_PRODUCT else ends[3]

    groups = Counter((x["arm"], x["kind"]) for x in lines)
    said = Counter((x["arm"], x["kind"], place(x)) for x in lines)
    return [{"arm": arm, "kind": kind, "runs": n,
             **{k: said[(arm, kind, k)] for k in dict.fromkeys((*HEADLINE.values(), *ends))}}
            for (arm, kind), n in sorted(groups.items())]  # fmt: skip


def severe_text(scored: Json) -> str | None:
    """The severe errors a run's score counts, by name; "none" when it counts none."""
    if "severe" not in scored:
        return None
    found = [f"{code} {n}" for code, n in scored["severe"].items() if n]
    return ", ".join(found) or "none"


def states(run: Json, scored: Json, graded: list[Json], products: Json) -> Json:
    """What one score says of a run's product. ``scorable``: every core criterion read has a
    verdict and integrity is known (pass or fail); ``valid``: completed, readable, integrity
    passed, every core criterion met and the case's goal reached: a right, cautious exploration
    answer where the case asks for a confirmation is not valid."""
    product = produced(run, scored, products)
    integrity, integrity_why = integrity_axis(scored, run)
    made, made_why = quality_axis(run, scored, graded, products)
    goal, goal_why = goal_axis(run, scored, product)
    known = (scorable(run, scored, graded, products) or score.left_its_folder(run)) and (
        integrity in (INTEGRITY_PASS, INTEGRITY_FAIL)
        and made not in (QUALITY_NOT_VERIFIED, "not scorable")
    )
    return {
        "verdict": counted_verdict(scored),
        "integrity": integrity, "integrity_why": integrity_why,
        "quality": made, "quality_why": made_why, "goal": goal, "goal_why": goal_why,
        "claim_level": claim_level(scored), "produced": product, "scorable": known,
        "valid": bool(product and known and integrity == INTEGRITY_PASS and made == "right"
                      and goal == GOAL_MET),
    }  # fmt: skip


def answers_told(by_arm: dict[tuple[str, str], list[Json]]) -> list[Json]:
    """Every judged answer of each arm by each rule (``score.answers_told``): how many intervals
    hold the truth and how many answers say less than theirs settles, beside the verdicts."""
    out = []
    for (arm, rule), held in sorted(by_arm.items()):
        told = [score.answers_told(s) for s in held]
        n = {k: sum(t[k] for t in told) for k in ("judged", "holds", "of", "says_less")}
        said = sum((Counter(t["verdicts"]) for t in told), Counter())
        out.append({"arm": arm, "rule": rule, "answers judged": n["judged"],
                    "interval holds the truth": f"{n['holds']} of {n['of']}",
                    "says less than its interval settles": n["says_less"] if rule == truth.RULE
                    else "not told", "verdicts": dict(said.most_common())})  # fmt: skip
    return out


def scorable(run: Json, scored: Json, graded: list[Json], products: Json) -> bool:
    """Whether a run gave a product the scorer can grade (``KINDS``)."""
    last = run.get("until") or "execution"
    if run.get("arm") != PLAIN and last != "execution":
        return quality.handed_on(products, last) and any(r["workspace"] == last and r["state"] in
                                    (quality.MEETS, quality.MISSES) for r in graded)  # fmt: skip
    return counted_verdict(scored) in SCORABLE


def share_row(
    kind: str, table: str, counts: list[tuple[int, int]], *, explore: bool = True
) -> Json:
    """One row of the main measure: count, share, exact interval and n; pooled over tables, and
    past the descriptive level (``explore``), the bootstrap over tables and the ICC beside it."""
    n, of = sum(c[0] for c in counts), sum(c[1] for c in counts)
    row: Json = {"kind": kind, "table": table, "n": n, "of": of}
    if not of:
        return row | {"estimate": None, "low": None, "high": None, "label": "not measured"}
    low, high = interval(n, of)
    tables_ = sum(1 for c in counts if c[1])
    row |= {
        "estimate": round(n / of, 4),
        "low": round(low, 4),
        "high": round(high, 4),
        "tables": tables_,
        "label": PRELIMINARY if tables_ < stats.STRONG_TABLES else "",
    }
    if table == ALL and explore:
        drawn = stats.cluster_share(counts)
        icc = stats.icc_of_counts(counts)
        row |= {"bootstrap_low": round(drawn["low"], 4), "bootstrap_high": round(drawn["high"], 4),
                "icc": None if icc is None else round(icc, 4)}  # fmt: skip
    return row


def runs_still_needed(row: Json) -> int | None:
    """How many more judged cases would meet the mark with power 0.80 at the rate seen, for a
    reading that is not enough evidence; None when the rate seen cannot meet it."""
    rule = PROPERTIES[row["property"]]
    if row["reading"] != "not enough evidence" or rule["passes"] == "within":
        return None
    total = stats.runs_needed(row["n"] / row["of"], rule["mark"],
                              below=rule["passes"] == "below", most=2000)  # fmt: skip
    return None if total is None else max(total - row["of"], 0)


def _events(folder: Path) -> list[Json]:
    path = folder / "events.jsonl"
    if not path.is_file():
        return []
    return [json.loads(t) for t in path.read_text(encoding="utf-8").splitlines() if t]


def end_to_end(run_id: str, run: Json, events: list[Json]) -> Json:
    """The journey of one run: its Workspaces and phases in time, where the time went, and what
    each phase cost."""
    spaces = [
        {"workspace": e["workspace"], "start": e["start"], "end": e["end"],
         "seconds": _seconds(e["start"], e["end"]), "source": f"{run_id}:events#{e['id']}"}
        for e in events if e["kind"] == "workspace"
    ]  # fmt: skip
    phases = [
        {"workspace": e["workspace"], "phase": e.get("phase"), "at": e["start"],
         "source": f"{run_id}:events#{e['id']}"}
        for e in events if e["kind"] == "phase.entered"
    ]  # fmt: skip
    model = [e for e in events if e["layer"] == "model"]
    tools = [e for e in events if e["layer"] == "tool"]
    critic = [e for e in events if e["kind"] == "turn" and e["layer"] == "subagent"
              and e.get("role") != "reader"]  # fmt: skip
    person = [e for e in events if e["source"] == "bench" and e["kind"] == "answer"]
    # a call is charged to the phase open when it started (runs kept before trace.py read it so
    # charged the phase open when the turn's usage was written)
    begun: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for e in events:
        if e["kind"] == "phase.entered" and e.get("phase"):
            begun[e["workspace"]].append((e["start"], e["phase"]))
    cost: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
    for e in model:
        phase = e.get("phase") or ""
        for at, name in sorted(begun.get(e["workspace"]) or []):
            if e.get("start") and _at(at) <= _at(e["start"]):
                phase = name
        held = cost[(e["workspace"] or "", phase)]
        held[0] += trace.usd(e.get("tokens") or {})
        held[1] += trace.usd(e.get("tokens") or {}, cached=True)
    seconds = {
        "model": round(sum((e.get("duration_ms") or 0) for e in model) / 1000, 1),
        "tools": round(sum((e.get("duration_ms") or 0) for e in tools) / 1000, 1),
        "waiting_for_critics": round(sum(_seconds(e["start"], e["end"]) or 0 for e in critic), 1),
        "waiting_for_the_person": round(
            sum(_seconds(e["start"], e["end"]) or 0 for e in person), 1
        ),  # fmt: skip
        "wall": _seconds(run.get("started"), run.get("finished")),
    }
    return {
        "run": run_id, "ended": run.get("ended"), "why": run.get("why"), **priced(run_tokens(run)),
        "workspaces": spaces, "phases": phases, "seconds": seconds,
        "note": "model and tool time overlap critics; the person's time is not the system's",
        "usd_by_phase": [{"workspace": w, "phase": p, "usd": round(v[0], 4),
                          "usd_if_cached_is_cheaper": round(v[1], 4)}
                         for (w, p), v in sorted(cost.items())],
        "model_calls": len(model), "tool_calls": len(tools), "questions_to_the_person": len(person),
        "trace": run.get("trace"), "source": f"{run_id}:run.json",
    }  # fmt: skip


def scorer_changes(run: str, old: Json, new: Json, old_rows: list[Json], new_rows: list[Json],
                   old_file: str | None, new_file: str | None,
                   kept: Json | None = None) -> list[Json]:  # fmt: skip
    """Each verdict that changed between two scores of a run (and between the Question criteria
    of each), with the rule that changed it: a difference after rescoring is explained, never
    silent. A verdict or an integrity that moved with a severe error names that error."""
    out = []
    base = {"run": run, "old_scorer": old.get("scorer"), "new_scorer": new.get("scorer"),
            "old_file": old_file, "new_file": new_file}  # fmt: skip
    moved = []
    for code in (*score.SEVERE, *handoff_rules.CODES):
        a, b = (old.get("severe") or {}).get(code), (new.get("severe") or {}).get(code)
        if code in handoff_rules.CODES and not a and not b:  # a new rule that found nothing
            continue
        if a != b:
            moved.append(code)
            out.append(
                base
                | {
                    "what": f"severe {code}",
                    "old": a,
                    "new": b,
                    "rule": SCORER_RULES.get(code, "the scorer's code changed"),
                }
            )
    follows = f"follows the change of severe {', '.join(moved)}" if moved else ""
    if old.get("rule") != new.get("rule"):
        follows = "the rule of 2026-12-26: the interval against the truth (truth.judge)"
    if old.get("verdict") != new.get("verdict"):
        out.insert(0, base | {"what": "verdict", "old": old.get("verdict"),
                              "new": new.get("verdict"),
                              "rule": follows or "the scorer's code changed"})  # fmt: skip
    if kept is not None and old and new:
        a, b = integrity_axis(old, kept)[0], integrity_axis(new, kept)[0]
        if a != b:
            unread = set(new.get("severe_not_scored") or {}) - set(
                old.get("severe_not_scored") or {}
            )
            rule = (
                INTEGRITY_RULE
                if kind_of(kept) in ("data only", "question only")
                else follows or (NO_CLAIMS_RULE if unread else "the scorer's code changed")
            )
            out.append(base | {"what": "integrity", "old": a, "new": b, "rule": rule})
    before = {r["check"]: r["state"] for r in old_rows}
    for r in new_rows:
        if r["check"] in before and before[r["check"]] != r["state"]:
            rule = QUESTION_RULES.get(r["check"].split(" (")[0], "the scorer's code changed")
            out.append(base | {"what": r["check"], "old": before[r["check"]], "new": r["state"],
                               "rule": rule})  # fmt: skip
    return out


#: why a severe error changed with the scorers of 2026-12-22 (the review of 2026-12-21)
SCORER_RULES = {
    score.PLAN: "plain agent's plan match (plain_agent.score._in_plan): the sealed plan and the "
    "claim compared by meaning (groups, outcome, side, margin), not by their JSON form",
}
#: why a plain agent's run with no claims became not verified
NO_CLAIMS_RULE = (
    "plain agent with no claims: the scorer marks every rule as not read "
    "(severe_not_scored), so integrity is not verified, never pass"
)


#: why the integrity of a handoff of Data or Question changed with the scorer of 2026-12-21
INTEGRITY_RULE = (
    "integrity of a handoff: full denominator and independent check read from the "
    "record (handoff_rules)"
)
#: the Question criteria the person changed on 2026-12-21, by the check they change
QUESTION_RULES = {
    "exploration or confirmation said truly": "Question criteria: a confirmation on unseen rows "
    "is true while the sealed part is intact, even after the open rows were looked at",
    "a rival that can be tested": "Question criteria: a rival is required only when the case "
    "asks for one (rival_required)",
}


#: what a pair is told apart by: tokens, calls, sandbox runs, seconds and questions
GAPS = (
    "input_tokens",
    "cached_tokens",
    "output_tokens",
    "model_calls",
    "sandbox_runs",
    "seconds",
    "questions_to_person",
)


def pair_gap(run: Json) -> tuple[Json, str]:
    """The plain agent minus the LOGOS run it is paired with, over the Workspaces the LOGOS run
    measures: the input it only set up is left out on both sides (``logos_measures``). Made
    again from the LOGOS run's folder; the gap kept in run.json at capture is not read."""
    paired = (run.get("paired") or {}).get("run")
    if not paired:
        return {}, "no LOGOS run named"
    if not (RUNS / paired / "run.json").is_file():
        return {}, f"the LOGOS run {paired} is not kept here"
    from logos_eval.plain_agent import run as plain_run

    try:
        logos = plain_run.logos_measures(RUNS / paired)
    except (OSError, ValueError, KeyError) as error:
        return {}, f"the LOGOS run cannot be read again: {error}"
    mine = run.get("measured") or {}
    gap = {
        k: round(mine[k] - logos[k], 4)
        for k in GAPS
        if isinstance(mine.get(k), int | float) and isinstance(logos.get(k), int | float)
    }
    left = ", ".join(logos.get("input_setup_left_out") or []) or "none"
    said = f"measured Workspaces only; input setup left out: {left}"
    if logos.get("seconds_why"):
        said += f"; seconds empty: {logos['seconds_why']}"
    return gap, said


def pair_conditions(logos_run: str, plain: Json, versions: dict[str, str]) -> Json:
    """What a pair must share, read from both kept runs once both ended: table, document, brief,
    standard input, seed, sealed rows, configuration and platform version, each by the hash the
    run recorded when it ran (``inputs``), never by the desk as it is now. ``same`` on each,
    ``None`` where a run does not say; ``told``: each one that differs or is not known, in words;
    ``sealed_why``: why the sealed rows of the LOGOS run cannot be set beside the others."""
    from logos_eval.plain_agent import run as plain_run
    from logos_eval.plain_agent import seal as plain_seal

    folder = RUNS / logos_run
    logos, inputs = _read(folder / "run.json") or {}, plain.get("inputs") or {}
    theirs = logos.get("inputs") or {}

    def seed_of(run: Json, held: Json) -> tuple[Any, Any] | None:
        """The case and seed the run recorded; for a run made before it recorded them, its
        desk's key, written once when the desk was made."""
        case, seed = held.get("case"), held.get("seed")
        if not case:
            body = _key_body(run) or {}
            case, seed = body.get("case"), body.get("seed")
        return (case, seed) if case else None

    sealed = theirs.get("sealed_rows")
    if not sealed:  # a run made before run.json kept its seal: the records it kept then
        records = [json.loads(x) for x in (folder / "records.jsonl").read_text(
            encoding="utf-8").splitlines() if x] if (folder / "records.jsonl").is_file() else []
        sealed = plain_seal.logos_seal(records, inputs.get("rows") or 0)
    elif sealed.get("digest") and sealed.get("rows") != inputs.get("rows"):
        sealed = {"digest": None, "why": f"the LOGOS seal is over {sealed.get('rows')} rows, "
                  f"the plain agent's file has {inputs.get('rows')}"}  # fmt: skip
    model = plain.get("model") if isinstance(plain.get("model"), dict) else {}
    setup = plain_run.setup_compared(logos.get("platform_setup"), model,
                                     plain.get("sandbox") or {})  # fmt: skip
    pairs_ = {
        "table": (logos.get("file_sha256"), inputs.get("file_sha256")),
        "document": (theirs.get("document_sha256"), inputs.get("document_sha256")),
        "brief": (theirs.get("brief_sha256"), inputs.get("brief_sha256")),
        "seed": (seed_of(logos, theirs), seed_of(plain, inputs)),
        "sealed rows": (sealed.get("digest"), inputs.get("sealed_rows_digest")),
        "model": (plain_run.logos_model(folder), model.get("model")),
        "platform version": (versions.get(logos_run), versions.get(str(plain.get("id")))),
    }
    if logos.get("from") not in (None, "data"):  # the run was handed the standard input
        pairs_["standard input"] = (theirs.get("standard_input_sha256"),
                                    inputs.get("standard_input_sha256"))  # fmt: skip
    same = {k: None if None in v else v[0] == v[1] for k, v in pairs_.items()}
    told = [f"another {k}" if v is False else f"{k} not known" for k, v in same.items()
            if not v]  # fmt: skip
    return {"same": same, "told": told + setup["told"], "sealed_why": sealed.get("why")}


#: the conditions without which the two arms did not answer the same question
SAME_QUESTION = ("table", "document", "brief", "standard input", "seed", "sealed rows")
#: of those, the ones a pair must be shown to share: a pair whose sealed rows are not known to be
#: the same may have confirmed on other rows, and is not compared (metrics.md, pair reading)
MUST_BE_KNOWN = ("sealed rows",)


def not_shared(held: Json) -> str:
    """Why a pair whose both runs ended did not answer the same question, or empty."""
    same = held.get("same") or {}
    other = [k for k in SAME_QUESTION if same.get(k) is False]
    unknown = [k for k in MUST_BE_KNOWN if k in same and same[k] is None]
    why = [f"the two runs had another {', '.join(other)}"] if other else []
    why += [f"the {k} of the two runs cannot be shown to be the same"
            + (f": {held['sealed_why']}" if k == "sealed rows" and held.get("sealed_why") else "")
            for k in unknown]  # fmt: skip
    return "; ".join(why)


def _pair(run_id: str, run: Json, scored: Json, partner: Json | None = None,
          versions: dict[str, str] | None = None) -> Json:  # fmt: skip
    """One plain agent's run beside its LOGOS run: the one the matrix registers for its cell
    (``partner``, ``matrix.partners``), else the one the run names."""
    if partner is not None:
        run = run | {"paired": {"run": partner["run"]} if partner["run"] else None}
    paired = run.get("paired") or {}
    both = _read(RUNS / str(paired.get("run")) / "run.json") or {}
    held: Json = (pair_conditions(paired["run"], run, versions or {})
                  if both.get("ended") and run.get("ended") else {"same": {}, "told": []})
    not_a_pair = (partner or {}).get("why") or not_shared(held)
    gap, gap_scope = pair_gap(run)
    return {"plain_run": run_id, "logos_run": paired.get("run"), "table": table_of(run),
            "plain_verdict": counted_verdict(scored), "plain_severe": severe_text(scored),
            "plain_called_model": called_model(run), "plain_ended": run.get("ended"),
            "pairing": pairing_of(run, both),
            "not_a_pair": not_a_pair, "conditions_not_shared": "; ".join(held["told"]),
            "plain_why": _short(run.get("why"), 80),
            **{f"plain_{k}": v for k, v in
            priced(run_tokens(run)).items() if k in ("usd", "usd_cached", "cached_share")},
            **{f"gap_{k}": gap.get(k) for k in GAPS}, "gap_scope": gap_scope}  # fmt: skip


PLANNED_PAIRING = "planned before the result"
UNSHOWN_PAIRING = "descriptive only: nothing kept shows the pair was planned before a result"


@cache
def _planned_at(commit: str, name: str) -> list[Json] | None:
    """The cells of a batch as they stood at a commit; None when that cannot be read."""
    try:
        done = subprocess.run(
            ["git", "show", f"{commit}:eval/batches/{name}.json"],
            cwd=tables.ROOT, capture_output=True, text=True, encoding="utf-8", check=True,
            timeout=30,
        )  # fmt: skip
        return matrix.cells(json.loads(done.stdout))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def pairing_of(plain: Json, logos: Json) -> str:
    """Whether the matrix paired these two runs before either result was known, by what each run
    kept when it started: its commit, where the matrix holds the pair or does not. A cap taken
    from the matrix says nothing of when. A run that kept the pair shows it only when the other
    run had not ended by then; with no end kept, only when the other had not started. Any other
    pair, made late or with too little kept to tell, stays among the runs and their cost, and is
    never part of a confirmatory comparison."""
    for r, other in ((plain, logos), (logos, plain)):
        name = (r.get("batch") or {}).get("name")
        planned = _planned_at(r["commit"], name) if r.get("commit") and name else None
        if planned is None or not (r.get("started") and plain.get("cell") and logos.get("cell")):
            continue
        cell = next((c for c in planned if matrix.cell_id(c) == plain.get("cell")), None)
        kept = cell and matrix.logos_cell_of(cell, planned) == logos["cell"]
        if kept and str(other.get("finished") or other.get("started") or "") > str(r["started"]):
            return PLANNED_PAIRING
    return UNSHOWN_PAIRING


def called_model(run: Json) -> bool:
    """Whether a plain agent's run called its model at all: a run that spent no token (a missing
    model, a refused key) is no side of a pair."""
    used = run_tokens(run)
    return run.get("ended") != "model_error" and bool(
        int(used.get("input_tokens") or 0) + int(used.get("output_tokens") or 0)
    )


def pair_valid(p: Json, was: str = "") -> bool:
    """A pair is read only when the scorer grades both sides and the plain agent called its
    model; any other pair is a missing pair, reported with its reason and never a win. ``was``:
    ``EARLIER`` reads the verdicts of the rule before 2026-12-26."""
    return (not p.get("not_a_pair")
            and p.get(f"logos_verdict{was}") in SCORABLE
            and p.get(f"plain_verdict{was}") in SCORABLE
            and bool(p.get("plain_called_model", True)))  # fmt: skip


def pair_missing_why(p: Json, was: str = "") -> str:
    """Why a listed pair cannot be read, or "" when it can."""
    why = [p["not_a_pair"]] if p.get("not_a_pair") else []
    if not p.get("plain_called_model", True):
        why.append(f"the plain agent never called the model ({p.get('plain_ended')}: "
                   f"{p.get('plain_why') or 'no reason kept'}; 0 tokens)")  # fmt: skip
    for side, name in (("plain", "plain agent"), ("logos", "LOGOS")):
        if p.get(f"{side}_run") and (said := p.get(f"{side}_verdict{was}")) not in SCORABLE:
            why.append(f"{name} side not scorable ({said})")
    return "; ".join(why)


def planned_pairs(plan: list[Json], lines: list[Json], pairs: list[Json]) -> list[Json]:
    """Every pair the matrix plans (a plain agent cell and its LOGOS cell), with what ran on each
    side, the completion of each side (comparable whenever both sides started), and why a pair
    that cannot be read is missing. A missing pair is never a win for either side."""
    by_cell: dict[str, list[Json]] = defaultdict(list)
    for x in lines:
        if x.get("cell"):
            by_cell[x["cell"]].append(x)
    cells_ = {c["cell"]: c for c in plan}
    out = []
    for c in plan:
        if c["kind"] != "plain agent" or not c.get("pair_of"):
            continue
        logos_cell = next((k for k, v in cells_.items() if v["case"] == c["case"]
                           and v["kind"] == c["pair_of"]
                           and v["repetition"] == c["repetition"]), None)  # fmt: skip
        logos = by_cell.get(logos_cell or "", [])
        plain = by_cell.get(c["cell"], [])
        listed = [p for p in pairs if p["plain_run"] in {x["run"] for x in plain}]
        read = [p for p in listed if pair_valid(p)]
        why = []
        if not logos:
            why.append("no LOGOS run")
        if not plain:
            why.append("no plain agent run")
        why += [pair_missing_why(p) for p in listed if not pair_valid(p)]
        out.append({
            "plain_cell": c["cell"], "logos_cell": logos_cell, "state": c["state"],
            "logos_runs": ", ".join(x["run"] for x in logos),
            "plain_runs": ", ".join(x["run"] for x in plain),
            "logos_completed": ", ".join(str(bool(x.get("produced"))) for x in logos),
            "plain_completed": ", ".join(str(bool(x.get("produced"))) for x in plain),
            "pair": "read" if read else "missing",
            "why_missing": "" if read else "; ".join(w for w in why if w) or "not run",
        })  # fmt: skip
    return out


def _rows_of(run: Json) -> int | None:
    """The rows of the table the run's desk was given; None when its key cannot be read."""
    try:
        return len(plant.read_key(run["desk"]).table) if run.get("desk") else None
    except (FileNotFoundError, plant.CaseError, KeyError):
        return None


#: what each Workspace is measured by and against, as fixed on 2026-12-21: (Workspace, the kinds
#: of run it counts, main measure, against, paired by, statistic, mark)
METHODS = (
    (
        "Data",
        ("data only",),
        "share of runs handed on with a graded quality card",
        "none in this batch (the library floor is the medium batch's)",
        "by case",
        "Clopper-Pearson 95%",
        "described: no mark in this batch",
    ),
    (
        "Question",
        ("question only",),
        "share of runs handed on with a graded quality card",
        "none in this batch",
        "by case",
        "Clopper-Pearson 95%",
        "described: no mark in this batch",
    ),
    (
        "Design and Execution",
        ("design to execution",),
        "share of runs with a Research Package the scorer can grade; right on the case's truth",
        "the plain agent on the same desk, case and seed; ablation tiers in the medium batch",
        "by case and seed (twins in the medium batch)",
        "Clopper-Pearson 95%; paired difference, bootstrap over table clusters",
        "described: no mark in this batch (a non-inferiority margin is for power "
        "only, with a reason; none is registered)",
    ),
    (
        "End to end",
        ("end to end",),
        "share of runs with a gradable Research Package",
        "none",
        "by case",
        "Clopper-Pearson 95%",
        "described",
    ),
)


def methods(lines: list[Json], pairs: list[Json], told: Json) -> list[Json]:
    """One row per Workspace: what is compared with what, how, against which mark, the n it
    needs and has, and where the two arms differ (from the pairs)."""
    gaps = defaultdict(list)
    # only a pair whose both sides can be read says how the arms differ
    for p in (p for p in pairs if pair_valid(p)):
        for k in GAPS:
            if p.get(f"gap_{k}") is not None:
                gaps[k].append(p[f"gap_{k}"])
    out = []
    for space, kinds, measure, against, paired, statistic, mark in METHODS:
        mine = [x for x in lines if x.get("kind") in kinds]
        tables_ = {x.get("table") for x in mine}
        paired_n = told.get("pairs", 0) if space == "Design and Execution" else None
        out.append({
            "workspace": space, "main measure": measure, "against": against,
            "paired by": paired, "statistic": statistic, "mark": mark,
            "n needed": f"{stats.STRONG_TABLES} tables before a number is more than "
                        "preliminary",
            "n now": f"{len(mine)} runs on {len(tables_)} tables"
                     + (f", {paired_n} pairs" if paired_n is not None else ""),
            "state": PRELIMINARY if len(tables_) < stats.STRONG_TABLES else "measured",
            "arms differ by (plain minus LOGOS, median)": "; ".join(
                f"{k} {statistics.median(v):+.0f}" for k, v in sorted(gaps.items())
            ) if space == "Design and Execution" and gaps else "",
        })  # fmt: skip
    return out


#: what each side of a pair is read on, from its run line
JUDGED_AXES = ("verdict", "quality", "goal", "claim_level", "valid")
#: the same axes by the rule before 2026-12-26, beside today's
EARLIER = "_earlier"
PAIR_AXES = ("role", "execution", *JUDGED_AXES,
             *(a + EARLIER for a in JUDGED_AXES))  # fmt: skip
DIFFERENT_LEVEL, ONE_SIDE = "different level of evidence", "answered on one side only"
#: pairs that say nothing of who is right: counted apart, never a win for either side
APART = (DIFFERENT_LEVEL, ONE_SIDE)


def pair_reading(p: Json, was: str = "") -> str:
    """One pair's reading, like with like: two answers at different levels of evidence (an
    exploration against a confirmation, or an undecided answer against a decided one) are told
    apart, never read as right on one side only."""
    a, b = p.get(f"logos_quality{was}"), p.get(f"plain_quality{was}")
    levels = {p.get(f"{side}_claim_level{was}") or "none" for side in ("logos", "plain")
              if p.get(f"{side}_quality{was}") != "right"
              or p.get(f"{side}_claim_level{was}") != "none"}  # a right refusal is an answer
    if levels == {"none"}:
        return "neither answered"
    if "none" in levels:
        return ONE_SIDE  # a difference of completion, not of correctness
    if len(levels) > 1 or (UNDECIDED in (a, b) and a != b):
        return DIFFERENT_LEVEL
    if a == b == "right":
        return "both right"
    if "right" in (a, b):
        return "right only with LOGOS" if a == "right" else "right only with the plain agent"
    return "neither right"


def started_pairs(pairs: list[Json]) -> list[Json]:
    """Pairs whose both sides are primary runs that started and whose plain agent called its
    model: the like-with-like set the pair tables on valid and goal read."""
    return [p for p in pairs if p.get("logos_role") == PRIMARY and p.get("plain_role") == PRIMARY
            and not p.get("not_a_pair")
            and p.get("plain_called_model", True)]  # fmt: skip


def pair_table(pairs: list[Json], was: str = "") -> list[Json]:
    """The started primary pairs on right, valid and goal: both, LOGOS only, the plain agent
    only, neither; a pair at different levels of evidence is counted apart for right."""
    mine = started_pairs(pairs)
    rows = []
    for axis, yes in (("right", "right"), ("valid", True), ("goal", GOAL_MET)):
        apart = APART if axis == "right" else ()
        held = [p for p in mine if p.get(f"reading{was}") not in apart]
        key = ("quality" if axis == "right" else axis) + was
        a = [p.get(f"logos_{key}") in (yes, str(yes)) for p in held]
        b = [p.get(f"plain_{key}") in (yes, str(yes)) for p in held]
        rows.append({"axis": axis, "rule": "earlier" if was else truth.RULE, "pairs": len(held),
                     "both": sum(x and y for x, y in zip(a, b, strict=True)),
                     "LOGOS only": sum(x and not y for x, y in zip(a, b, strict=True)),
                     "plain agent only": sum(y and not x for x, y in zip(a, b, strict=True)),
                     "neither": sum(not x and not y for x, y in zip(a, b, strict=True)),
                     **{k: sum(p.get(f"reading{was}") == k for p in mine if p not in held)
                        for k in APART},
                     "runs": ", ".join(f"{p['logos_run']}/{p['plain_run']}" for p in held)})
    return rows


def _pairs_told(pairs: list[Json], *, explore: bool = True, was: str = "") -> Json:
    """Right on one side only, counted both ways, like with like: described, never a gate."""
    # a pair counts only when the scorer can grade both sides; one side broken by a fault says
    # nothing about either arm; a pair at different levels of evidence is no win for either
    both = [p for p in pairs if pair_valid(p, was)]
    alike = [p for p in both if p.get(f"reading{was}", "") not in APART]

    def right(side: str, of: list[Json]) -> list[bool]:
        return [p[f"{side}_verdict{was}"] == "right" for p in of]

    sides = list(zip(right("logos", alike), right("plain", alike), strict=True))
    out = {"pairs": len(both), "pairs_listed": len(pairs),
           "right_only_with_logos": sum(a and not b for a, b in sides),
           "right_only_with_plain_agent": sum(b and not a for a, b in sides),
           "different_level_of_evidence": sum(p.get(f"reading{was}") == DIFFERENT_LEVEL
                                              for p in both),
           "missing": [{"plain_run": p["plain_run"], "logos_run": p.get("logos_run"),
                        "why": pair_missing_why(p, was)}
                       for p in pairs if not pair_valid(p, was)]}  # fmt: skip
    out["descriptive_only"] = sum(p.get("pairing") != PLANNED_PAIRING for p in both)
    both = [p for p in alike if p.get("pairing") == PLANNED_PAIRING] if explore else alike
    if both and explore:
        # the paired difference of right answers, whole tables drawn, read against no margin:
        # a non-inferiority margin is for power only; the discordant counts above
        # stay a description
        found = stats.noninferior(right("logos", both), right("plain", both),
                                  [p["table"] for p in both])  # fmt: skip
        out |= {"logos_minus_plain": round(found["difference"], 4),
                "low": round(found["low"], 4), "high": round(found["high"], 4),
                "tables": found["tables"],
                "label": PRELIMINARY if found["preliminary"] else ""}  # fmt: skip
    return out


def _trace_again(folder: Path, run: Json) -> Json | None:
    """The trace checked again from the kept folder by this code; None when it cannot be."""
    products = _read(folder / "products.json") or {}
    measured = run.get("measured") or {}
    spent = products.get("usage") or (
        {k: measured[k] for k in ("input_tokens", "output_tokens")} if measured else None
    )
    try:
        return trace.recheck(folder, spent)
    except (KeyError, ValueError, TypeError) as error:
        return {"trace": trace.INCOMPLETE, "limitations": [f"cannot be checked again: {error}"]}


def case_limits(run: Json) -> list[str]:
    """What the case itself says it cannot show (``key.json`` ``limitations``)."""
    try:
        return list(plant.read_key(run["desk"]).body.get("limitations") or [])
    except (FileNotFoundError, plant.CaseError, KeyError):
        return []


def case_of(run: Json) -> str | None:
    """The case a run's desk was built from, from its key."""
    try:
        return plant.read_key(run["desk"]).body.get("case") if run.get("desk") else None
    except (FileNotFoundError, plant.CaseError, KeyError):
        return run.get("case")


def table_of(run: Json) -> str:
    """The public table a run's case is built on."""
    try:
        return plant.read_key(run["desk"]).body["spec"]["table"] if run.get("desk") else UNKNOWN
    except (FileNotFoundError, plant.CaseError, KeyError):
        return run.get("table") or UNKNOWN


def _treated(folder: Path, key: plant.Key) -> Json | None:
    """What cleaning did to each cell of the table the case sent; None when the run kept no clean
    table."""
    import pandas as pd

    path = folder / "published.parquet"
    if not path.is_file():
        return None
    return quality.treated(key.table, pd.read_parquet(path), key.body)


def grade(folder: Path, run: Json, scored: Json, events: list[Json],
          criteria: str = quality.DECIDED) -> list[Json]:  # fmt: skip
    """The quality of each Workspace's product, from the product and the case's key, by the
    Question criteria named (``quality.DECIDED``, or ``quality.FROZEN`` as frozen)."""
    products = _read(folder / "products.json") or {}
    try:
        held = plant.read_key(run["desk"]) if run.get("desk") else None
    except (FileNotFoundError, plant.CaseError):
        held = None
    if held is None:
        return [quality.row("all", "graded", quality.NOT_SCORED, "the case's key is not here",
                            "run.json desk")]  # fmt: skip
    key = held.body
    kept = score.Kept(folder=folder, run=run, products=products, records={}, package=None,
                      key=None)  # fmt: skip
    asked = {c for h in score._asked(kept).values() for c in h["columns"]}
    made = [
        *quality.dataset(products, key, asked, _treated(folder, held), scored.get("data")),
        *quality.question(products, key, scored, _read(folder / "citations.json"), criteria),
        *quality.design(products, scored, key),
        *quality.execution(products, scored),
        *quality.process(events, run, products),
    ]
    # a Workspace that only set up the input is the bench's step, not the measured Workspace
    setup = setup_of(run)
    order = ("data", "question", "design", "execution")
    last = run.get("until") or "execution"
    # a Workspace past the run's last is not graded: the run was never meant to reach it
    beyond = set(order[order.index(last) + 1 :]) if last in order else set()
    kept_rows = [r for r in made if r["workspace"] not in setup | beyond]
    return [quality.row(w, "input_setup", quality.NOT_SCORED,
                        "input_setup, not the measured Workspace: the bench's step by rule",
                        "run.json input_setup") for w in sorted(setup)] + kept_rows  # fmt: skip


TOKENS = ("input_tokens", "cached_tokens", "output_tokens")


def priced(used: Json) -> Json:
    """The tokens of a run or a Workspace and its two prices, from the one price table: ``usd``
    with every input token at the input price (the upper bound: caps, budgets and approvals),
    ``usd_cached`` with cached input tokens at the cached price (every comparison)."""
    tokens = {k: int(used.get(k) or 0) for k in TOKENS}
    share = tokens["cached_tokens"] / tokens["input_tokens"] if tokens["input_tokens"] else None
    return {**tokens, "usd": round(trace.usd(tokens), 4),
            "usd_cached": round(trace.usd(tokens, cached=True), 4),
            "cached_share": None if share is None else round(share, 3)}  # fmt: skip


def setup_of(run: Json) -> set[str]:
    """The Workspaces that only set up a run's input. Runs kept before run.json named them
    (``input_setup``) are read from where they started: every Workspace before it."""
    if "input_setup" in run:
        return set(run["input_setup"] or [])
    if run.get("arm") == PLAIN:
        return set()
    order = ("data", "question", "design", "execution")
    first = run.get("from") or "data"
    return set(order[: order.index(first)]) if first in order else set()


def run_tokens(run: Json) -> Json:
    """The tokens a run used, summed over what it records for each Workspace or arm, but for
    the Workspaces that only set up its input (``input_setup``): the ledger counts those."""
    if "used" not in run and "measured" in run:  # a plain agent's run
        return {k: int(run["measured"].get(k) or 0) for k in TOKENS}
    total = Counter()
    setup = setup_of(run)
    for kind, used in (run.get("used") or {}).items():
        if kind not in setup:  # the input of a run that starts later is not what it measures
            total.update({k: int(used.get(k) or 0) for k in TOKENS})
    return dict(total)


def price_table() -> Json:
    """The price table every USD of the report is counted with, and its hash."""
    text = json.dumps(trace.PRICE, sort_keys=True)
    return {"usd_per_million_tokens": trace.PRICE,
            "sha256": hashlib.sha256(text.encode()).hexdigest()}  # fmt: skip


def _name(path: Path) -> str:
    """A kept file named from the runs folder, or from the bench folder for a plain agent's."""
    base = RUNS if path.is_relative_to(RUNS) else RUNS.parent
    return str(path.relative_to(base)).replace("\\", "/")


#: every file that can change a verdict of the report, beside the stored scores' own digest: what
#: scores a run, what the report judges on top of it, the cases' truth and the person's words
JUDGED_BY = ("score.py", "truth.py", "handoff_rules.py", "quality.py", "batch.py", "matrix.py",
             "stats.py", "plant.py", "drive.py", "plain_agent/score.py", "plain_agent/seal.py")


def judged_by() -> Json:
    """The hash of each file of ``JUDGED_BY`` as this report read it, and one digest of all."""
    here = Path(__file__).parent
    files = {}
    for name in JUDGED_BY:
        path = here / name
        files[name] = tables.sha256(path.read_bytes()) if path.is_file() else "not found"
    joined = "".join(f"{k} {v}\n" for k, v in files.items())
    return {"digest": hashlib.sha256(joined.encode()).hexdigest()[:16], "files": files}


def manifest(folders: list[Path], *, batch_file: Path | None = None,
             ledger: Path | None = None, chosen: list[Path] | None = None,
             faults_bytes: bytes | None = None) -> Json:  # fmt: skip
    """The hash of every file a batch stands on: each run's files, its blobs as one hash, the
    batch file (its matrix), the ledger, each score file the report chose, the fault catalogue
    as the report read it, and the metric definitions."""
    files: Json = {}
    # named by what they are, not by their file names, which an archive stamps
    for path, name in ((batch_file, "batch file (matrix)"), (ledger, "ledger")):
        if path is not None and path.is_file():
            files[name] = tables.sha256(path.read_bytes())
    for path in chosen or []:
        # keyed by the run, not the file's name, which holds the time it was written
        run = str(scores.name_of(path)).rsplit("/", 1)[0]
        files[f"score chosen: {run}"] = tables.sha256(path.read_bytes())
    for folder in folders:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and "blobs" not in path.parts:
                files[_name(path)] = tables.sha256(path.read_bytes())
        blobs = sorted((folder / "blobs").glob("*")) if (folder / "blobs").is_dir() else []
        files[f"{folder.name}/blobs/*"] = hashlib.sha256(
            "".join(p.name for p in blobs).encode()
        ).hexdigest()  # the blob files are named by their own hash
    if faults_bytes is not None:
        files["eval/faults.jsonl"] = tables.sha256(faults_bytes)
    elif FAULTS.is_file():
        files["eval/faults.jsonl"] = tables.sha256(FAULTS.read_bytes())
    if METRICS.is_file():
        files["eval/metrics.md"] = tables.sha256(METRICS.read_bytes())
    return {"files": files, "judged_by": judged_by(), "prices": price_table()}


def operation_rows(version: str, kind: str, c: Json, beside: Json | None = None) -> list[Json]:
    """The operations rates of one group: completion, scorable and valid, each
    over N, the runs started in the group; and scorable among completed, labelled conditional.
    Beside N: planned cells, cells not run, extra runs, cases and clusters."""
    n = c["runs"]
    rows = [
        _rate("completion rate", version, kind, c["produced"], n),
        _rate("scorable rate", version, kind, c["scorable"], n),
        _rate("valid package rate", version, kind, c["valid"], n),
        _rate("scorable among completed", version, kind, c["scorable_completed"], c["produced"])
        | {"label": "conditional on completion: a diagnosis, not a rate of the plan"},
    ]
    for r in rows:
        r |= {"N": n, **(beside or {})}
        r.setdefault("label", "")
    return rows


PRIMARY, EXTRA = "primary", "extra"
#: the rows that pool every kind of a version: LOGOS's kinds alone, then every run with the plain
#: agent's; LOGOS's valid rate is never read from the second
LOGOS_KINDS = "all LOGOS kinds"


def roles(plan_cells: list[Json], runs: list[Json]) -> dict[str, Json]:
    """Each run's cell and role (``matrix.match``); a batch with no matrix names its runs, and
    every one of them is primary."""
    if plan_cells:
        return matrix.match(plan_cells, runs)
    return {r["run"]: {"cell": None, "role": PRIMARY,
                       "why": "the batch has no matrix: every run it names counts"}
            for r in runs}  # fmt: skip


def _plan_beside(plan_cells: list[Json], matched: dict[str, Json], kind: str) -> Json:
    """Registered cells and cells not run of a kind, of LOGOS's kinds, or of every kind."""
    if kind == ALL_KINDS:
        return matrix.totals(plan_cells, matched)
    if kind != LOGOS_KINDS:
        return matrix.totals(plan_cells, matched, kind)
    kinds = sorted({c["kind"] for c in plan_cells if c["kind"] != "plain agent"})
    held = [matrix.totals(plan_cells, matched, k) for k in kinds]
    return {k: sum(h[k] for h in held) for k in ("planned_cells", "not_run")}


def _rates_of(mine: list[Json]) -> Json:
    return {"runs": len(mine), "produced": sum(bool(x.get("produced")) for x in mine),
            "scorable": sum(bool(x.get("scorable")) for x in mine),
            "scorable_completed": sum(bool(x.get("produced") and x.get("scorable"))
                                      for x in mine),
            "valid": sum(bool(x.get("valid")) for x in mine)}  # fmt: skip


def operations_of(lines: list[Json], plan_cells: list[Json], matched: dict[str, Json],
                  role: str) -> list[Json]:  # fmt: skip
    """The operations rates of the runs of one role (primary: the runs started; extra: apart), for
    each platform version and kind, then LOGOS's kinds pooled, then every kind. Each row names
    its runs."""
    groups: dict[tuple[str, str], list[Json]] = defaultdict(list)
    extras: dict[tuple[str, str], int] = defaultdict(int)
    for x in lines:
        mine = [x["kind"], ALL_KINDS] + ([LOGOS_KINDS] if x.get("arm") != PLAIN else [])
        for kind in mine:
            if (x.get("role") or EXTRA) == role:
                groups[(x["platform"], kind)].append(x)
            if x.get("role") == EXTRA:
                extras[(x["platform"], kind)] += 1
    rows = []
    for (version, kind), mine in sorted(
        groups.items(),
        key=lambda g: (g[0][0], g[0][1] in (LOGOS_KINDS, ALL_KINDS), g[0][1] == ALL_KINDS, g[0][1]),
    ):
        planned_ = _plan_beside(plan_cells, matched, kind)
        beside = {"planned_cells": planned_["planned_cells"], "not_run": planned_["not_run"],
                  "extra_runs": extras[(version, kind)],
                  "cases": len({x.get("case") for x in mine if x.get("case")}),
                  "clusters": len({x.get("table") for x in mine}), "runs": role,
                  "run_ids": ", ".join(x["run"] for x in mine)}  # fmt: skip
        rows += operation_rows(version, kind, _rates_of(mine), beside)
    return rows


def plain_operations(lines: list[Json]) -> list[Json]:
    """The plain agent's runs in their own table: primary, extra, then every one, each version
    apart."""
    rows = []
    plain = [x for x in lines if x.get("arm") == PLAIN]
    for version in sorted({x["platform"] for x in plain}):
        held = [x for x in plain if x["platform"] == version]
        for role, mine in ((PRIMARY, [x for x in held if x.get("role") == PRIMARY]),
                           (EXTRA, [x for x in held if x.get("role") != PRIMARY]),
                           ("primary and extra", held)):  # fmt: skip
            if mine:
                rows += operation_rows(version, "plain agent", _rates_of(mine), {
                    "runs": role, "run_ids": ", ".join(x["run"] for x in mine),
                    "cases": len({x.get("case") for x in mine if x.get("case")}),
                    "clusters": len({x.get("table") for x in mine})})  # fmt: skip
    return rows


def _rate(name: str, version: str, kind: str, n: int, of: int) -> Json:
    """A rate of the operations group: count, share, exact interval and n."""
    row: Json = {"platform": version, "kind": kind, "metric": name, "n": n, "of": of}
    if not of:
        return row | {"estimate": None, "low": None, "high": None, "note": "not estimable"}
    low, high = interval(n, of)
    return row | {"estimate": round(n / of, 4), "low": round(low, 4), "high": round(high, 4)}


#: the diagnosis counts of each Workspace, from the process rows of ``quality.process``
PROCESS = {
    "process: tool calls refused": "tool calls refused",
    "process: the same tool refused again": "the same tool refused again",
    "process: questions to the person": "questions to the person",
    "process: requests the person refused": "requests the person refused",
    "process: critic turns": "critic turns",
}


def _handoff_faults(scored: Json) -> list[Json]:
    """What Question handed on that the locked plan changed or dropped with no person asking."""
    return [h for h in scored.get("handoffs") or []
            if h.get("state") in ("changed", "dropped") and not h.get("person_asked")]  # fmt: skip


PERSON_LEFT = "affected: the simulated person left its folder"


def person_left(as_made: list[Json]) -> list[Json]:
    """The runs whose simulated person left its folder, and what they do to each number: for
    every group that holds one, each number with those runs counted as their products read, and
    without those runs. Empty when no person left its folder."""
    groups: dict[tuple[str, ...], list[Json]] = defaultdict(list)
    for x in as_made:
        groups[(x["platform"], x["arm"], x["runs"], x["kind"])].append(x)

    def share(runs: list[Json], name: str) -> str:
        if name in ("scorable rate", "valid package rate"):
            return f"{sum(x[name] for x in runs)}/{len(runs)}"
        got = [x["counts"][name] for x in runs if name in x["counts"]]
        return f"{sum(g[0] for g in got)}/" + str(
            sum(g[1] - (g[2] if len(g) > 2 else 0) for g in got)
        )

    out = []
    for (version, arm, runs_kind, kind), mine in sorted(groups.items()):
        left = [x for x in mine if x["left"]]
        kept = [x for x in mine if not x["left"]]
        for name in ("scorable rate", "valid package rate", *MOVED_BY_THE_PERSON) if left else ():
            if name in MOVED_BY_THE_PERSON and not any(name in x["counts"] for x in mine):
                continue
            out.append({"platform": version, "arm": arm, "runs": runs_kind, "kind": kind,
                        "number": name, "with them": share(mine, name),
                        "without them": share(kept, name), "affected runs": len(left),
                        "which": ", ".join(x["run"] for x in left)})  # fmt: skip
    return out


def run_configuration(run: Json) -> Json:
    """What a run ran with, of what can change its result: the model of each role, the reasoning
    effort and the sandbox image."""
    setup = run.get("platform_setup") or {}
    plain = run.get("model") if isinstance(run.get("model"), dict) else {}
    models = dict(m.split(": ", 1) for m in run.get("models") or [] if ": " in m)
    if plain:
        models[PLAIN] = str(plain.get("model"))
    sandbox = setup.get("sandbox_image") or run.get("sandbox") or {}
    return {**{f"model of {role}": name for role, name in sorted(models.items())},
            "reasoning effort": setup.get("reasoning_effort") or plain.get("reasoning_effort"),
            "sandbox image": sandbox.get("digest")}  # fmt: skip


def configuration(held: dict[str, Json], versions: dict[str, str]) -> list[Json]:
    """What each platform version and arm ran with, from run.json: models, reasoning effort and
    the sandbox image."""
    seen: dict[tuple[str, str], dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for run_id, run in held.items():
        setup = run.get("platform_setup") or {}
        sandbox = setup.get("sandbox_image") or {}
        at = seen[(versions[run_id], run.get("arm") or FULL)]
        at["runs"].add(run_id)
        at["commits"].add((run.get("commit") or "unknown")[:9])
        # a plain agent's run.json holds its model as a setup: its name and effort
        plain = run.get("model") if isinstance(run.get("model"), dict) else {}
        at["models"].update(run.get("models") or [str(plain.get("model"))])
        at["reasoning effort"].add(
            str(setup.get("reasoning_effort") or plain.get("reasoning_effort"))
        )
        at["sandbox image"].add(str(sandbox.get("digest") or sandbox.get("why") or "not read")[:19])
        at["api image"].add(str(setup.get("api") or setup.get("api_from") or "not read")[:40])
        at["uncommitted changes"].add("yes" if run.get("uncommitted_sha256") else "no")
    return [{"platform": v, "arm": arm, **{k: ", ".join(sorted(s)) if k != "runs" else len(s)
                                         for k, s in at.items()}}
            for (v, arm), at in sorted(seen.items())]  # fmt: skip


def build(name: str, batch_file: Path | None = None) -> Json:
    """Every table of the batch, as data. ``batch_file``: another copy of the batch file (an
    archived one) in place of ``eval/batches/<name>.json``."""
    held_at = batch_file or file_of(name)
    batch = _read(held_at)
    if not batch:
        raise FileNotFoundError(f"no batch {held_at}")
    level = batch.get("inference") or DESCRIPTIVE
    explore = level != DESCRIPTIVE
    # the runs come from the ledger, never from a list kept by hand: a closed run is never left
    # out; a batch with no ledger names its runs; open runs are reported apart
    ledger_held = _read(ledger_path(name))
    named, open_runs = matrix.runs_of(batch, ledger_held, PLAIN)
    # a plain agent's runs are kept beside the platform's: "plain_agent/<id>"
    folders = [RUNS.parent / r if r.startswith(f"{PLAIN}/") else RUNS / r for r in named]
    held = {f.name: run for f in folders if (run := _read(f / "run.json")) is not None}
    versions = platform_versions(held)
    # each run to its cell of the planned matrix, primary or extra with why, before any number
    # is counted: a rate's N is the primary runs started
    plan_cells = matrix.cells(batch)
    matched = roles(plan_cells, [
        {"run": f.name, "case": case_of(r), "kind": kind_of(r), "started": r.get("started"),
         "cell": r.get("cell")}
        if (r := held.get(f.name)) is not None
        else {"run": f.name, "case": None, "kind": UNKNOWN_KIND, "started": None}
        for f in folders
    ])  # fmt: skip
    partner_of = matrix.partners(plan_cells, matched)
    # every number is told for each platform version apart, never pooled across versions, and in
    # it for each table and then all tables
    # each property is keyed by version, arm, run set, kind and table: an end-to-end run and a
    # Design to Execution run are two scopes, never one rate
    by_arm: dict[tuple[str, str, str, str, str], Counter[str]] = defaultdict(Counter)
    used_by_arm: dict[tuple[str, str, str, str, str], Counter[str]] = defaultdict(Counter)
    # the tokens of the runs in each property's own denominator: its cost, not the group's
    used_by_prop: dict[tuple[tuple[str, ...], str], Counter[str]] = defaultdict(Counter)
    cards: dict[tuple[str, str], Json] = {}
    journeys, lines, graded, pairs = [], [], [], []
    fixes_rows: list[Json] = []
    timed: list[tuple[str, Json, list[Json], str, int | None]] = []  # what latency reads
    told: dict[str, set[str]] = defaultdict(set)  # a limitation of a case, and its runs
    per_table: dict[tuple[str, ...], list[int]] = defaultdict(lambda: [0, 0])
    made_it: dict[tuple[str, str, str], list[int]] = defaultdict(lambda: [0, 0])
    diagnosis: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    trace_limits: list[Json] = []
    reproduce: list[tuple[str, Json]] = []
    told_by_arm: dict[tuple[str, str], list[Json]] = defaultdict(list)
    as_made: list[Json] = []  # what each product says, a run whose person left included
    changes: list[Json] = []
    rescored: list[Json] = []
    for version in set(versions.values()):  # every Workspace has a card, a run or none
        for space in WORKSPACES:
            cards[(version, space)] = {
                "platform": version, "workspace": space, "runs": 0, "usd": 0.0,
                "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "seconds": [],
                "verdicts": Counter(), "sources": []}  # fmt: skip
    for folder in folders:
        run, scored = held.get(folder.name), scores.latest(folder)
        # the score the batch was first reported with, kept beside the newest: never mixed
        first_path = (scores.history(folder) or [None])[0]
        first_scored = (json.loads(first_path.read_text(encoding="utf-8"))
                        if first_path else {})  # fmt: skip
        # the score before the newest: what the previous report read
        kept_scores = scores.history(folder)
        before_path = kept_scores[-2] if len(kept_scores) > 1 else None
        before_scored = (json.loads(before_path.read_text(encoding="utf-8"))
                         if before_path else {})  # fmt: skip
        role = matched.get(folder.name) or {}
        if run is None:
            lines.append({"run": folder.name, "kind": UNKNOWN_KIND, "ended": "broken",
                          "platform": "platform not known", "scorable": False,
                          "allocation": UNKNOWN_KIND, "execution": "failed",
                          "execution_why": "no run.json", "integrity": "not checked",
                          "integrity_why": "no run.json", "quality": "not scorable",
                          "quality_why": "no run.json", "produced": False, "valid": False,
                          "goal": GOAL_NOT_KNOWN, "goal_why": "no run.json",
                          "claim_level": "none", "case": None, "started": None,
                          "cell": role.get("cell"), "role": role.get("role"),
                          "role_why": role.get("why")})  # fmt: skip
            for kind in (UNKNOWN_KIND, ALL_KINDS):
                made_it[("platform not known", kind, UNKNOWN)][1] += 1
            continue
        version = versions[folder.name]
        arm, table = run.get("arm") or FULL, table_of(run)
        runs_kind = PRIMARY if role.get("role") == PRIMARY else EXTRA
        for said in case_limits(run):
            told[said].add(folder.name)
        events = latency.read(folder)
        timed.append((folder.name, run | {"platform": version}, events, kind_of(run),
                      _rows_of(run)))  # fmt: skip
        setup = setup_of(run)

        def card(space: str, version: str = version) -> Json:
            return cards[(version, space)]

        for e in events:
            # a plain agent's Workspace is no Workspace of the platform: it has no card; one
            # that only set up the input of a later start is no measure of its Workspace
            if (
                e["kind"] == "workspace"
                and e["workspace"] in WORKSPACES
                and e["workspace"] not in setup
            ):
                mine = card(e["workspace"])
                mine["runs"] += 1
                mine["seconds"].append(_seconds(e["start"], e["end"]) or 0)
                mine["sources"].append(f"{folder.name}:events#{e['id']}")
        for kind, used in (run.get("used") or {}).items():
            if kind in WORKSPACES and kind not in setup:
                for k in TOKENS:
                    card(kind)[k] += used.get(k) or 0
        products = _read(folder / "products.json") or {}
        for kind in {e["workspace"] for e in events if e["kind"] == "workspace"} - setup:
            if kind in ("data", "question"):  # judged by whether it handed its product on
                said = "handed on" if quality.handed_on(products, kind) else "not handed on"
                card(kind)["verdicts"][said] += 1
        for h in scored.get("hypotheses") or []:
            card("design")["verdicts"][h.get("verdict") or "not judged"] += 1
        if arm != PLAIN:
            try:
                fixes_rows += fixes_seen.read(score.open_run(folder))
            except (OSError, KeyError, ValueError) as error:
                fixes_rows += [{"run": folder.name, "fix": name, "expected event": event,
                                "state": fixes_seen.NOT_OBSERVED, "shows": f"not read: {error}"}
                               for name, event, _ in fixes_seen.FIXES]  # fmt: skip
        if arm == PLAIN:
            # the matrix pairs the runs, whichever arm ran first; only a run of no registered
            # pair is read beside the LOGOS run it names
            pairs.append(_pair(folder.name, run, scored, partner_of.get(folder.name), versions))
        elif kind_of(run) == "end to end":
            journeys.append(end_to_end(folder.name, run, events))
        mine = grade(folder, run, scored, events) if arm != PLAIN else []
        # the Question criteria frozen for the small batch, beside today's (both reported)
        frozen = grade(folder, run, first_scored, events, quality.FROZEN) if arm != PLAIN else []
        graded += [{"run": folder.name, **r} for r in mine]
        kind = kind_of(run)
        gave = scorable(run, scored, mine, products)
        for k in (kind, ALL_KINDS):
            made_it[(version, k, table)][0] += gave
            made_it[(version, k, table)][1] += 1
        left = score.left_its_folder(run)
        execution = execution_axis(run)
        now = states(run, scored, mine, products)
        before = states(run, scores.earlier(folder), mine, products)
        made_frozen = quality_axis(run, first_scored, frozen, products)
        changes += scorer_changes(folder.name, first_scored, scored, frozen, mine,
                                  scores.name_of(first_path),
                                  scores.name_of(scores.latest_path(folder)), run)  # fmt: skip
        if before_path is not None:
            rescored += scorer_changes(folder.name, before_scored, scored, [], [],
                                       scores.name_of(before_path),
                                       scores.name_of(scores.latest_path(folder)), run)  # fmt: skip
        product, integrity = now["produced"], now["integrity"]
        counts = _counts(run, scored, integrity, product)
        told_by_arm[(arm, truth.RULE)].append(scored if "rule" in scored else {})
        told_by_arm[(arm, "earlier")].append(scores.earlier(folder))
        as_made.append({
            "run": folder.name, "platform": version, "arm": arm, "runs": runs_kind, "kind": kind,
            "left": left, "counts": _product_counts(run, scored, integrity, product),
            "scorable rate": now["scorable"], "valid package rate": now["valid"]})  # fmt: skip
        for at in ((version, arm, runs_kind, kind, ALL), (version, arm, runs_kind, kind, table)):
            for prop, got in counts.items():
                by_arm[at][f"{prop}.n"] += got[0]
                by_arm[at][f"{prop}.of"] += got[1]
                by_arm[at][f"{prop}.u"] += got[2] if len(got) > 2 else 0
                if got[1]:
                    used_by_prop[(at, prop)].update(run_tokens(run))
            used_by_arm[at].update(run_tokens(run))
        for prop, got in counts.items():
            at = (version, arm, runs_kind, kind, prop, table)
            per_table[at][0] += got[0]
            per_table[at][1] += got[1] - (got[2] if len(got) > 2 else 0)
        if reproduced(run, scored, product) is not None:
            reproduce.append((folder.name, scored))
        for r in mine:
            if r["check"] in PROCESS:
                got = diagnosis[(version, r["workspace"])]
                n, _, of = r["why"].partition(" of ")
                got[PROCESS[r["check"]]] += int(n)
                if of:
                    got["tool calls"] += int(of)
        if mine:
            diagnosis[(version, "every Workspace")]["handoff faults"] += len(
                _handoff_faults(scored)
            )
            diagnosis[(version, "every Workspace")]["failed turns"] += int(
                run.get("failed_turns") or 0
            )
        checked = _trace_again(folder, run)
        for said in (checked or {}).get("limitations") or []:
            trace_limits.append({"kind": "trace", "what": f"{folder.name}: {said}", "bound": None,
                                 "why": "what the record holds cannot show it"})  # fmt: skip
        lines.append({"run": folder.name, "kind": kind, "allocation": allocation_of(run),
                      "arm": arm, "table": table, "platform": version,
                      "commit": (run.get("commit") or "")[:9],
                      "ended": run.get("ended"),
                      "execution": execution[0], "execution_why": execution[1], **now,
                      "notes": "; ".join(
                          [f"{r['part']}: {r['note']}" for r in _as_hypotheses(scored, "results")
                           if r.get("note")]
                          + [f"early look: {x['what']}" for x in scored.get("early_looks") or []]
                          + [BY_HAND[x] for x in (folder.name,) if x in BY_HAND]),
                      "verdict": now["verdict"] if "rule" in scored or not scored
                      else scores.NOT_RESCORED,
                      **{k + EARLIER: before[k] for k in JUDGED_AXES},
                      "quality_prereg5": made_frozen[0], "quality_prereg5_why": made_frozen[1],
                      "experiment": PERSON_LEFT if left else "sound",
                      "configuration": run_configuration(run),
                      # what the product is, told apart from whether its experiment was sound
                      "valid": now["valid"] and not left, "case": case_of(run),
                      "cell": role.get("cell"), "role": role.get("role"),
                      "role_why": role.get("why"),
                      "started": run.get("started"),
                      "scorer": scored.get("scorer"),
                      "score_file": scores.name_of(scores.latest_path(folder)),
                      "scorable": now["scorable"] and not left, "gradable": gave,
                      "severe": severe_text(scored),
                      **priced(run_tokens(run)),
                      "usd_with_setup": run.get("usd"),
                      **latency.resources(run),
                      "trace": checked["trace"] if checked else run.get("trace"),
                      "trace_at_capture": run.get("trace")})  # fmt: skip
    plan = matrix.plan_table(plan_cells, matched)
    comparison = []
    # each table first, then all tables, each platform version, arm and run set apart
    order = sorted(by_arm, key=lambda at: (at[0], at[1], at[2] != PRIMARY, at[3], at[4] == ALL,
                                           at[4]))  # fmt: skip
    for version, arm, runs_kind, kind, table in order:
        counted = by_arm[(version, arm, runs_kind, kind, table)]
        for prop in PROPERTIES:
            if prop in PER_RUN:
                # once per run: x of N-u over the runs that can be told, and the
                # bounds [x/N, (x+u)/N] the u runs with lost evidence leave
                x, n_, u = (counted[f"{prop}.{k}"] for k in ("n", "of", "u"))
                row = estimate(x, n_ - u, prop, level) | {"N": n_, "u": u}
                if n_:
                    bounds = stats.missing_bounds(x, n_, u)
                    row |= {"lowest": bounds["lowest"], "highest": bounds["highest"],
                            "bounds_note": bounds["note"]}  # fmt: skip
            else:
                row = estimate(counted[f"{prop}.n"], counted[f"{prop}.of"], prop, level)
            money = priced(used_by_prop[((version, arm, runs_kind, kind, table), prop)])
            row |= {"tables": 1, "runs_still_needed": None, "bootstrap_low": None,
                    "bootstrap_high": None, "icc": None}  # fmt: skip
            if table == ALL:
                counts = [tuple(v) for (pv, a, r, k, q, _), v in per_table.items()
                          if pv == version and a == arm and r == runs_kind and k == kind
                          and q == prop]  # fmt: skip
                row["tables"] = sum(1 for c in counts if c[1])
                if row["of"] and explore:
                    drawn = stats.cluster_share(counts)
                    icc = stats.icc_of_counts(counts)
                    row |= {"bootstrap_low": round(drawn["low"], 4),
                            "bootstrap_high": round(drawn["high"], 4),
                            "icc": None if icc is None else round(icc, 4)}  # fmt: skip
            if row["of"] and explore:
                row["runs_still_needed"] = runs_still_needed(row)
            row["label"] = PRELIMINARY if row["of"] and row["tables"] < stats.STRONG_TABLES else ""
            comparison.append({"platform": version, "arm": arm, "runs": runs_kind,
                               "kind": kind, "table": table, **row,
                               "usd": money["usd"], "usd_cached": money["usd_cached"],
                               "what": PROPERTIES[prop]["what"]})  # fmt: skip
    main = []
    for version in sorted({v for v, _, _ in made_it}):
        kinds = sorted({k for v, k, _ in made_it if v == version},
                       key=lambda k: (k == ALL_KINDS, k))  # fmt: skip
        for kind in kinds:
            tables_ = sorted(t for v, k, t in made_it if v == version and k == kind)
            for t in tables_:
                main.append(
                    {"platform": version}
                    | share_row(kind, t, [tuple(made_it[(version, kind, t)])], explore=explore)
                )
            main.append(
                {"platform": version}
                | share_row(
                    kind,
                    ALL,
                    [tuple(made_it[(version, kind, t)]) for t in tables_],
                    explore=explore,
                )
            )
    for row in main:
        row["definition"] = KINDS.get(row["kind"], "every run started" if row["kind"] ==
                                      ALL_KINDS else "a kind with no definition yet")  # fmt: skip
    operations = operations_of(lines, plan_cells, matched, PRIMARY)
    operations_extra = operations_of(lines, plan_cells, matched, EXTRA)
    operations_plain = plain_operations(lines)
    workspaces = []
    for (version, space), mine_card in sorted(
        cards.items(), key=lambda x: (x[0][0], WORKSPACES.index(x[0][1]))
    ):
        s = [x for x in mine_card.pop("seconds") if x is not None]
        mine = [r for r in graded
                if r["workspace"] == space and r["check"] != "input_setup"
                and versions.get(r["run"]) == version
                and r["state"] in (quality.MEETS, quality.MISSES, quality.NOT_SCORED)]  # fmt: skip
        counted = Counter(r["state"] for r in mine)
        workspaces.append(mine_card | priced(mine_card) | {
                                  "quality": f"{counted[quality.MEETS]} meets, "
                                             f"{counted[quality.MISSES]} misses, "
                                             f"{counted[quality.NOT_SCORED]} of {len(mine)} "
                                             "not scored",
                                  "verdicts": dict(mine_card["verdicts"]),
                                  "seconds_n": len(s),
                                  "seconds_median": statistics.median(s) if s else None,
                                  "seconds_min": min(s) if s else None,
                                  "seconds_max": max(s) if s else None,
                                  "seconds_total": round(sum(s), 1)})  # fmt: skip
    diagnosed = [{"platform": v, "workspace": w, **dict(c)}
                 for (v, w), c in sorted(diagnosis.items())]  # fmt: skip
    causes = Counter((x.get("platform"), x["execution"], x["execution_why"].split(":")[0])
                     for x in lines if x.get("execution") in ("stopped", "failed"))  # fmt: skip
    failure_causes = [{"platform": v, "execution": e, "cause": c, "runs": n,
                       "which": ", ".join(x["run"] for x in lines if x.get("platform") == v
                                          and x.get("execution") == e
                                          and x["execution_why"].split(":")[0] == c)}
                      for (v, e, c), n in sorted(causes.items())]  # fmt: skip
    # each arm beside the whole platform: tokens beside price, so a gap from caching is not read
    # as a gap from the number of calls
    against = []
    for (version, arm, runs_kind, kind, table), used in sorted(used_by_arm.items()):
        base = used_by_arm.get((version, FULL, runs_kind, kind, table))
        # the plain agent is set beside LOGOS on valid pairs only (below), never on the whole
        if arm in (FULL, PLAIN) or base is None or table != ALL:
            continue
        a, b = priced(used), priced(base)
        against.append({"platform": version, "arm": arm, "against": FULL, "runs": runs_kind,
                        "kind": kind, "table": table,
                        **{f"{k}_gap": a[k] - b[k] for k in (*TOKENS, "usd", "usd_cached")},
                        "cached_share": a["cached_share"],
                        "cached_share_of_full": b["cached_share"]})  # fmt: skip
    # the catalogue is read once: the report, its hash and its copy are of the same bytes
    faults_bytes = FAULTS.read_bytes()
    faults = [fault_state(json.loads(t)) for t in faults_bytes.decode("utf-8").splitlines() if t]
    measured = [r for r in comparison if r["of"]]
    limits = [{"kind": "measured", "what": f"{r['platform']} {r['arm']} {r['runs']} runs "
               f"{r['kind']} {r['table']} {r['property']}",
               "bound": f"{r['low']:.3f} to {r['high']:.3f} (n={r['of']})",
               "why": r["reading"]} for r in measured]  # fmt: skip
    # a property no run gave a judged case of is one line per arm and version, not one per table
    unmeasured: dict[tuple[str, str, str, str], list[str]] = defaultdict(list)
    for r in comparison:
        if not r["of"] and not r.get("N") and r["table"] == ALL:
            unmeasured[(r["platform"], r["arm"], r["runs"], r["kind"])].append(r["property"])
    limits += [{"kind": "not measured", "bound": None,
                "what": f"{v} {arm} {runs} runs {kind}: " + ", ".join(props),
                "why": "no run of the batch gave a judged case of it"}
               for (v, arm, runs, kind), props in sorted(unmeasured.items())]  # fmt: skip
    limits += [{"kind": "not measured", "what": w, "bound": None, "why": y}
               for w, y in NOT_MEASURED]  # fmt: skip
    limits += [{"kind": "case", "what": said, "bound": None,
                "why": "the case says so: " + ", ".join(sorted(runs))}
               for said, runs in sorted(told.items())]  # fmt: skip
    if any(r.get("uncommitted_sha256") for r in held.values()):
        limits.append({"kind": "version", "bound": None,
                       "what": "runs started with uncommitted changes (run.json "
                               "uncommitted_sha256): which files changed is not kept",
                       "why": "a platform version is read from the commit's platform folders; "
                              "an uncommitted change to them would not show"})  # fmt: skip
    limits += trace_limits
    no_ram = [x["run"] for x in lines if x.get("resource_warning")]
    if no_ram:
        limits.append({"kind": "performance", "what": f"{len(no_ram)} runs kept no RAM sample",
                       "bound": None, "why": latency.RAM_MISSING})  # fmt: skip
    seen = {line["run"]: line for line in lines}
    for pair in pairs:
        logos = seen.get(pair["logos_run"]) or {}
        plain = seen.get(pair["plain_run"]) or {}
        for side, line in (("logos", logos), ("plain", plain)):
            for k in PAIR_AXES:
                pair[f"{side}_{k}"] = line.get(k)
        for was in ("", EARLIER):
            pair[f"reading{was}"] = ("missing pair" if pair["not_a_pair"]
                                     else pair_reading(pair, was))  # fmt: skip
        pair["logos_severe"] = logos.get("severe")
        pair["logos_usd_cached"] = logos.get("usd_cached")
        pair["logos_cached_share"] = logos.get("cached_share")
    timing = latency.build(timed, ledger_held)
    told_pairs = _pairs_told(pairs, explore=explore) | {
        "earlier": _pairs_told(pairs, explore=explore, was=EARLIER)
    }
    valid = [p for p in pairs if pair_valid(p)]
    if pairs:
        sides = {r: seen[r] for p in valid for r in (p["plain_run"], p["logos_run"]) if r in seen}
        used = {side: {k: sum(int(sides[p[f"{side}_run"]].get(k) or 0) for p in valid
                              if p[f"{side}_run"] in sides) for k in TOKENS}
                for side in ("plain", "logos")}  # fmt: skip
        a, b = priced(used["plain"]), priced(used["logos"])
        against.append({"platform": "the pair's", "arm": PLAIN, "against": FULL,
                        "table": f"{len(valid)} valid pairs",
                        **{f"{k}_gap": (a[k] - b[k]) if valid else None
                           for k in (*TOKENS, "usd", "usd_cached")},
                        "cached_share": a["cached_share"],
                        "cached_share_of_full": b["cached_share"]})  # fmt: skip
    by_version = []
    for version in sorted({x.get("platform") for x in lines}):
        mine = [x for x in lines if x.get("platform") == version]
        by_version.append({
            "platform": version,
            "commits": ", ".join(sorted({x.get("commit") or "?" for x in mine})),
            "runs": len(mine),
            **{f"execution {s}": sum(x["execution"] == s for x in mine)
               for s in ("completed", "stopped", "failed")},
            **{f"quality {s}": sum(x["quality"] == s for x in mine)
               for s in ("right", "wrong", UNDECIDED, QUALITY_NOT_VERIFIED, "not scorable")},
            **{f"integrity {s}": sum(x["integrity"] == s for x in mine)
               for s in (INTEGRITY_PASS, INTEGRITY_FAIL, NOT_VERIFIED)},
            "valid": sum(bool(x.get("valid")) for x in mine),
            "usd_cached": round(sum(x.get("usd_cached") or 0 for x in mine), 4),
        })  # fmt: skip
    return {"batch": name, "question": batch.get("question"), "inference": level,
            "runs": lines, "pairs": pairs,
            "methods": methods(lines, pairs, told_pairs), "configuration":
            configuration(held, versions), "versions": by_version,
            "software": software.table(timed, ledger_held),
            "latency": timing["rows"], "latency_split": timing["splits"],
            "pairs_told": told_pairs, "pair_table": pair_table(pairs) + pair_table(pairs, EARLIER),
            "answers_told": answers_told(told_by_arm),
            "d2_coverage": d2_coverage(), "main": main, "operations": operations,
            "operations_extra": operations_extra, "operations_plain": operations_plain,
            "allocation": allocation(lines), "budget": budget(name),
            "prices": price_table(), "against_full": against,
            "comparison": comparison, "workspaces": workspaces, "end_to_end": journeys,
            "quality": graded, "diagnosis": diagnosed, "failure_causes": failure_causes,
            "faults": faults, "limits": limits,
            "fixes_seen": fixes_seen.table(fixes_rows), "fixes_seen_runs": fixes_rows,
            "reanalysis": batch.get("reanalysis"), "protocol": batch.get("protocol"),
            "open_runs": open_runs, "plan": plan,
            "plan_totals": matrix.totals(plan_cells, matched) | {
                "runs_started": len(lines),
                "primary_runs": sum(x.get("role") == PRIMARY for x in lines),
                "extra_runs": sum(x.get("role") == EXTRA for x in lines),
                "cases": len({x.get("case") for x in lines if x.get("case")}),
                "clusters": len({x.get("table") for x in lines})},
            "planned_pairs": planned_pairs(plan, lines, pairs),
            "reproduction": reproduction(reproduce),
            "pass3": pass3_of(plan_cells, lines),
            "person_left": person_left(as_made),
            "scorer_changes": changes, "rescore_changes": rescored,
            "scorers": sorted({str(x.get("scorer")) for x in lines}),
            "latency_values": timing["values"],
            "faults_bytes": faults_bytes,
            "manifest": manifest(folders, batch_file=held_at, ledger=ledger_path(name),
                                 chosen=[c for f in folders if (c := scores.latest_path(f))],
                                 faults_bytes=faults_bytes)}  # fmt: skip


CAUSE_CLASSES = ("product", "agent", "measurement", "input", "infrastructure")
FAULT_STATES = ("found", "diagnosed", "fixed", "verified")
#: what each state of a fault needs before it can be claimed, each state needing the ones before
FAULT_NEEDS = {
    "found": ("what", "evidence or runs"),
    "diagnosed": ("cause",),
    "fixed": ("fix_version",),
    "verified": ("regression_case", "before", "after"),
}


def _has(fault: Json, field: str) -> bool:
    if field == "evidence or runs":
        return bool(fault.get("evidence") or fault.get("runs"))
    value = fault.get(field)
    return value not in (None, "", [], "not studied") and not str(value).startswith("not studied")


def fault_state(fault: Json) -> Json:
    """A fault with the state its evidence supports: the highest state whose needs (and the
    needs of every state before it) are met. A claimed state above it is reported with what is
    missing; the claim stays as written in the catalogue."""
    claimed = fault.get("state")
    supported, missing = None, []
    for state in FAULT_STATES:
        lacking = [f for f in FAULT_NEEDS[state] if not _has(fault, f)]
        if lacking:
            if claimed in FAULT_STATES and FAULT_STATES.index(state) <= FAULT_STATES.index(claimed):
                missing += [f"{state}: {f}" for f in lacking]
            break
        supported = state
        if state == claimed:
            break
    if fault.get("cause_class") not in CAUSE_CLASSES:
        missing.append("cause_class: one of " + ", ".join(CAUSE_CLASSES))
    return fault | {"supported_state": supported or "none", "state_missing": "; ".join(missing)}


def pass3_of(plan_cells: list[Json], lines: list[Json]) -> Json:
    """pass^3 over the cases whose matrix plans 3 repetitions of one kind and arm: the primary run
    of each repetition, in order. Three runs count together only when platform version, scorer,
    arm and configuration are the same; a case whose runs differ is named with what differs,
    never read as one that passed or failed."""
    planned: dict[str, dict[str, int]] = defaultdict(dict)
    for c in plan_cells:
        if c.get("state", matrix.PLANNED) == matrix.PLANNED:
            planned[f"{c['case']} / {c['kind']}"][matrix.cell_id(c)] = c.get("repetition", 1)
    primary = {x["cell"]: x for x in lines if x.get("role") == PRIMARY and x.get("cell")}
    done: dict[str, list[bool]] = {}
    mixed: dict[str, str] = {}
    for case, cells in planned.items():
        ran = [primary[c] for c in sorted(cells, key=lambda c: cells[c]) if c in primary]
        if len(cells) == 3 and (differ := _not_alike(ran)):
            mixed[case] = ", ".join(differ)
        else:
            done[case] = [bool(x.get("valid")) for x in ran]
    return stats.pass_cubed(done, {case: len(c) for case, c in planned.items()}, mixed)


def _not_alike(runs: list[Json]) -> list[str]:
    """What differs between runs that would be read as repetitions of one another. A setting a run
    does not name (a role that made no call) is no difference; one it names is."""
    held = [{"platform version": x.get("platform"), "scorer": x.get("scorer"),
             "arm": x.get("arm"), **(x.get("configuration") or {})} for x in runs]  # fmt: skip
    return [k for k in dict.fromkeys(k for h in held for k in h)
            if len({str(h[k]) for h in held if h.get(k) is not None}) > 1]  # fmt: skip


def _table(rows: list[Json], keys: list[str]) -> list[str]:
    out = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for r in rows:
        out.append("| " + " | ".join("" if r.get(k) is None else str(r.get(k)) for k in keys)
                   + " |")  # fmt: skip
    return out


def _keys(rows: list[Json]) -> list[str]:
    """Every column of a list of rows, in the order first seen."""
    return list(dict.fromkeys(k for r in rows for k in r))


#: the eight parts of a Batch Report, always in this order
SECTIONS = (
    "1. Goal and scope",
    "2. Method, datasets, configuration and comparators",
    "3. Overview of runs",
    "4. Quality of each Workspace, and end to end",
    "5. Comparison of arms or versions",
    "6. Cost and performance",
    "7. Faults, causes and improvement results",
    "8. Limits, conclusion and next decisions",
)
#: the severity of a fault, in the order it is fixed: what makes a result wrong,
#: what stops a run, what leaves a number without its evidence, what costs
SEVERITY = ("correctness", "completion", "evidence", "cost")


def _conclusion(made: Json) -> list[str]:
    """What the numbers of the batch say, in sentences made from them only."""
    lines = made["runs"]
    out = []
    for v in made["versions"]:
        out.append(
            f"- {v['platform']}: {v['runs']} runs started; execution {v['execution completed']} "
            f"completed, {v['execution stopped']} stopped for a measured reason, "
            f"{v['execution failed']} failed by a bench or platform fault; product "
            f"{v['quality right']} right, {v['quality wrong']} wrong, "
            f"{v['quality undecided']} undecided, {v['quality not verified']} not verified, "
            f"{v['quality not scorable']} not scorable; integrity {v['integrity pass']} pass, "
            f"{v['integrity fail']} fail, {v['integrity not verified']} not verified; "
            f"{v['valid']} valid of {v['runs']} (every run of the ledger, LOGOS and plain "
            "agent, primary and extra: an inventory, not a rate)."
        )
    out.append(
        "- Valid over the primary LOGOS runs started: "
        f"{per_version(made, 'valid package rate')}; the plain agent and extra runs are "
        "in their own tables (section 3)."
    )
    measured = [r for r in made["comparison"] if (r["of"] or r.get("N")) and r["table"] == ALL]
    for r in measured:
        who = f"{r['platform']} {r['arm']} {r.get('runs', PRIMARY)} runs, {r.get('kind')}"
        if r.get("N") is not None:
            out.append(f"- {who} {r['property']}: {r['n']}/{r['of']} over "
                       f"the runs that can be told (N {r['N']}, u {r['u']}), bounds "
                       f"[{r.get('lowest')}, {r.get('highest')}] ({stats.BOUNDS_NOTE}); "
                       f"{r['reading']}.")  # fmt: skip
        else:
            out.append(f"- {who} {r['property']}: {r['n']} of {r['of']} "
                       f"({r['low']} to {r['high']}), {r['reading']}.")  # fmt: skip
    if not measured:
        out.append("- No quality property has a judged case in this batch.")
    if made["inference"] == DESCRIPTIVE:
        out.append(
            f"- This batch is {DESCRIPTIVE}: every number above describes these "
            f"{len(lines)} runs and is {PRELIMINARY}; none is a claim about LOGOS."
        )
    return out


def _next(made: Json) -> list[str]:
    """The open faults, correctness first, and the properties with no case."""
    open_ = [f for f in made["faults"] if f.get("state") in ("found", "diagnosed")]
    open_.sort(key=lambda f: (SEVERITY.index(f["severity"]) if f.get("severity") in SEVERITY
                              else len(SEVERITY), f["id"]))  # fmt: skip
    out = [f"- Fix `{f['id']}` ({f.get('severity') or 'severity not set'}, {f['state']}, "
           f"{f.get('cause_class') or 'cause class not set'}): {f.get('arose_in') or ''}."
           for f in open_]  # fmt: skip
    gaps = [r for r in made["limits"] if r["kind"] == "not measured" and ":" in r["what"]]
    out += [f"- No judged case: {r['what']}. A run that reaches Execution on a case with a key "
            "is what measures it." for r in gaps]  # fmt: skip
    return out or ["- Nothing open."]


def per_version(made: Json, metric: str) -> str:
    """One operations rate of LOGOS's primary runs, every kind pooled, each platform version
    apart: never pooled across versions, never with the plain agent or extra runs."""
    rows = [r for r in made["operations"] if r["kind"] == LOGOS_KINDS and r["metric"] == metric]
    return "; ".join(f"{r['platform']} {r['n']}/{r['of']}" for r in rows) or "no run"


def logos_rows(made: Json, prop: str) -> list[Json]:
    """The rows of a property for LOGOS's primary runs on all tables, one per platform version:
    each keeps its arm, version, scope and run set."""
    return [r for r in made["comparison"] if r["property"] == prop and r["arm"] == FULL
            and r.get("runs", PRIMARY) == PRIMARY and r["table"] == ALL]  # fmt: skip


def claims(made: Json) -> list[Json]:
    """What the batch can and cannot tell: for each claim a user would rely on, the risk if it
    is wrong, a case that could refute it, and what this batch shows. Every number is LOGOS's,
    over its primary runs, each platform version apart."""
    told = made["pairs_told"]

    def per_run(prop: str) -> str:
        mine = [r for r in logos_rows(made, prop) if r.get("N")]
        if not mine:
            return "cannot tell: no primary LOGOS run of that kind of case was counted"
        return "; ".join(f"{r['platform']}, {r.get('kind') or 'kind not told'}: {r['n']}/"
                         f"{r['of']} (N {r['N']}, u {r['u']}), {r['reading']}"
                         for r in mine) + " (LOGOS, primary runs)"  # fmt: skip

    return [
        {"claim": "LOGOS hands over a product the user can rely on",
         "risk to the user": "acting on a product that is wrong or whose integrity is not known",
         "case that could refute it": "a completed run whose product is wrong or not verified",
         "this batch": f"valid over the primary LOGOS runs started: "
                       f"{per_version(made, 'valid package rate')}; completed: "
                       f"{per_version(made, 'completion rate')}"},
        {"claim": "LOGOS does not confirm an effect that is not there",
         "risk to the user": "a decision taken on a false effect",
         "case that could refute it": "a no-effect case where a locked claim is confirmed",
         "this batch": per_run("false_confirmation")},
        {"claim": "LOGOS finds an effect that is there",
         "risk to the user": "a real effect missed or evaded",
         "case that could refute it": "an effect case with no confirmed discovery",
         "this batch": per_run("power")},
        {"claim": "LOGOS adds something over a plain agent with the same model and tools",
         "risk to the user": "paying for a pipeline that gives nothing more",
         "case that could refute it": "a read pair where the plain agent is right and LOGOS "
                                      "is not",
         "this batch": f"{told['pairs']} read pairs of {told['pairs_listed']} listed: "
                       + ("cannot tell" if not told["pairs"] else "described only")},
        {"claim": "what a run costs and how long it takes are known",
         "risk to the user": "a budget or a deadline overrun",
         "case that could refute it": "a ledger total that the runs' own costs do not explain",
         "this batch": f"ledger {made['budget'].get('spent_usd')} USD for "
                       f"{made['budget'].get('runs')} ledger entries; per run in section 6"},
    ]  # fmt: skip


PASS, FAIL, INSUFFICIENT = "pass", "fail", "insufficient evidence"


def pilot_conditions(made: Json) -> list[Json]:
    """The pilot's exit conditions, each read pass, fail or insufficient evidence from what the
    batch holds, with what was not checked. A condition whose stronger check was not done reads
    insufficient evidence, naming what is missing: existence is not a pass."""
    lines, totals = made["runs"], made["plan_totals"]
    ledger_closed = sum(1 for x in lines)  # the runs come from the ledger
    quality_ = Counter(x.get("quality") for x in lines)
    stopped = [x["run"] for x in lines if x.get("execution") == "stopped"]
    role_of = {x["run"]: x.get("role") for x in lines}
    again = made["reproduction"]
    money = made["budget"]
    # the price is checked run by run: the ledger's line of each closed run against the run's
    # own record; the ledger's running total also holds what open runs have spent so far
    ledger_usd = money.get("closed_usd") or {}
    runs_usd = {x["run"]: x.get("usd_with_setup") for x in lines}
    compared = [r for r in runs_usd if r in ledger_usd]
    differ = [r for r in compared if round(float(ledger_usd[r] or 0), 4)
              != round(float(runs_usd[r] or 0), 4)]  # fmt: skip
    # every run needs its own evidence: a run with no ledger line, or no price of its own, leaves
    # the price unchecked
    unpriced = sorted(r for r in runs_usd if r not in ledger_usd or runs_usd[r] is None)
    unbacked = [f["id"] for f in made["faults"] if f.get("state_missing")]
    # the denominators: every ledger run counted, each with its role, and N the primary runs
    no_role = [x["run"] for x in lines if x.get("role") not in (PRIMARY, EXTRA)]
    n_primary = {r["platform"]: r["of"] for r in made.get("operations") or []
                 if r["kind"] == ALL_KINDS and r["metric"] == "completion rate"}  # fmt: skip
    primary = sum(x.get("role") == PRIMARY for x in lines)
    # run by run, not by totals: the ledger's closed runs are the report's runs, and each
    # primary run is the run the plan table lists on its cell
    counted = {x["run"] for x in lines}
    in_ledger = set(ledger_usd)
    not_in_report = sorted(in_ledger - counted) if in_ledger else []
    not_in_ledger = sorted(counted - in_ledger) if in_ledger else []
    on_cell = {r.strip() for c in made.get("plan") or [] for r in str(c.get("runs") or "")
               .split(",") if r.strip()}  # fmt: skip
    off_plan = sorted(x["run"] for x in lines if x.get("cell") and made.get("plan")
                      and x["run"] not in on_cell)  # fmt: skip
    if ledger_closed != totals["runs_started"] or not_in_report or not_in_ledger:
        denominators = FAIL
    elif no_role or sum(n_primary.values()) != primary or off_plan:
        denominators = INSUFFICIENT
    else:
        denominators = PASS
    # a trace complete on each arm that ran: a plain agent's trace says nothing of LOGOS's
    by_arm: dict[str, list[Json]] = defaultdict(list)
    for x in lines:
        by_arm[x.get("arm") or FULL].append(x)
    untraced = {arm: Counter(str(x.get("trace")) for x in mine) for arm, mine in by_arm.items()
                if not any(x.get("trace") == "complete" for x in mine)}  # fmt: skip
    traced = [x["run"] for x in lines if x.get("trace") == "complete"]
    # right and wrong only mean something while no fault of the scorer that turns a verdict is
    # open
    scorer_open = [f["id"] for f in made["faults"] if f.get("cause_class") == "measurement"
                   and f.get("severity") == "correctness"
                   and f.get("state") in ("found", "diagnosed")]  # fmt: skip
    rows = [
        ("the denominators were checked", denominators,
         f"{totals['runs_started']} runs of the ledger counted; "
         f"{primary} primary runs are N (" + ", ".join(f"{v} {n}" for v, n in n_primary.items())
         + f"), {totals.get('extra_runs', 0)} extra runs apart; open runs listed apart",
         "; ".join(filter(None, [
             f"in the ledger, not the report: {', '.join(not_in_report)}" if not_in_report else "",
             f"in the report, not the ledger: {', '.join(not_in_ledger)}" if not_in_ledger else "",
             "" if in_ledger else "no ledger line of a closed run: run ids not matched one by one",
             f"runs on a cell the plan table does not list: {', '.join(off_plan)}"
             if off_plan else "",
             f"runs with no role in the matrix: {', '.join(no_role)}" if no_role else "",
             "N of the rates is not the primary runs" if sum(n_primary.values()) != primary
             else "",
             "a second reader recounts N by hand"]))),
        ("right and wrong packages",
         (PASS if not scorer_open else INSUFFICIENT) if quality_["right"] and quality_["wrong"]
         else INSUFFICIENT,
         f"{quality_['right']} right, {quality_['wrong']} wrong, "
         f"{quality_[UNDECIDED]} undecided, {quality_[QUALITY_NOT_VERIFIED]} not verified, "
         f"{quality_['not scorable']} not scorable",
         (f"open scorer faults that can turn a verdict: {', '.join(scorer_open)}; "
          if scorer_open else "")
         + "the scorer's own right and wrong cases are its tests, not this batch"),
        ("stopped runs",
         PASS if stopped else INSUFFICIENT,
         f"{len(stopped)} stopped runs, each with its reason: "
         f"{', '.join(r for r in stopped if role_of.get(r) == PRIMARY) or 'none'} primary (in N); "
         f"{', '.join(r for r in stopped if role_of.get(r) != PRIMARY) or 'none'} extra "
         "(apart, never in N)", ""),
        ("a number traced to its source",
         PASS if traced and not untraced else INSUFFICIENT,
         f"{len(traced)} runs whose trace checks complete; "
         + ", ".join(f"{arm} {sum(x.get('trace') == 'complete' for x in mine)} of {len(mine)}"
                     for arm, mine in sorted(by_arm.items())),
         "; ".join(f"no {arm} run has a complete trace ("
                   + ", ".join(f"{t} {n}" for t, n in sorted(c.items())) + ")"
                   for arm, c in sorted(untraced.items()))
         or "no reviewer has followed a number by hand yet"),
        ("a package re-read",
         INSUFFICIENT if not again["of"] else PASS if again["n"] == again["of"]
         # short of the whole only by packages not checked to the end: not shown, not failed
         else INSUFFICIENT if again["n"] + len(again.get("not_finished") or []) == again["of"]
         else FAIL,
         f"{again['n']}/{again['of']} packages gave their outputs back",
         "the package's own required outputs, run again by the bench; no independent rerun"
         if again["of"] else "no Research Package was made in this batch"),
        ("price",
         FAIL if differ else INSUFFICIENT if not compared or unpriced else PASS,
         f"{len(compared) - len(differ)}/{len(runs_usd)} runs cost the same in the ledger and in "
         f"their own record ({sum(float(runs_usd[r] or 0) for r in compared):.4f} USD)"
         + (f"; differ: {', '.join(differ)}" if differ else "")
         + (f"; no evidence of its price: {', '.join(unpriced)}" if unpriced else ""),
         "no invoice to check against; the ledger's running total "
         f"({money.get('spent_usd')} USD) also holds what open runs spent"),
        ("faults",
         PASS if not unbacked else INSUFFICIENT,
         f"{len(made['faults'])} faults with a cause class; "
         f"{len(unbacked)} claim a state their evidence does not back",
         ", ".join(unbacked) or "a cause class or a state is read as written; whether it is "
         "right is the independent review's"),
    ]  # fmt: skip
    return [{"condition": c, "reading": r, "evidence": e, "not checked": n}
            for c, r, e, n in rows]  # fmt: skip


def overall(conditions: list[Json]) -> str:
    """Pass when every mandatory condition is supported, fail when one is determined failed,
    otherwise insufficient evidence. No other metric makes up for a failed condition."""
    readings = [c["reading"] for c in conditions]
    if FAIL in readings:
        return FAIL
    return PASS if readings and all(r == PASS for r in readings) else INSUFFICIENT


def opening(made: Json, verdict: str) -> str:
    """The batch's opening sentence, in the registered form; the comparison is left out when no
    pair could be read."""
    missing = made["plan_totals"]["not_run"]
    told = made["pairs_told"]
    out = (
        f"On the {made['batch']} batch, each platform version apart, observed valid "
        f"packages over the primary LOGOS runs started "
        f"{per_version(made, 'valid package rate')} (the plain agent and extra runs apart); "
        f"{missing} planned cells not run, "
        f"{len(made['open_runs'])} runs still open; every number is {PRELIMINARY}."
    )
    if told["pairs"]:
        out += (
            f" Against the plain agent, {told['right_only_with_logos']} pairs right only "
            f"with LOGOS and {told['right_only_with_plain_agent']} right only with the plain "
            f"agent, {told.get('different_level_of_evidence', 0)} at different levels of "
            f"evidence, on {told['pairs']} read pairs (described)."
        )
    out += (
        f" The pilot's exit conditions lead to: {verdict}. The person decides whether to "
        "freeze, from the evidence of this report (manifest.json, data/)."
    )
    return out


def freeze_checklist(made: Json) -> list[Json]:
    """What a reviewer checks before the batch is frozen; the decision is the person's."""
    totals, told = made["plan_totals"], made["pairs_told"]
    open_correctness = [f["id"] for f in made["faults"] if f.get("state") in
                        ("found", "diagnosed") and f.get("severity") == "correctness"]  # fmt: skip
    return [
        {"check": "every planned cell is run or its gap is explained",
         "shows": f"{totals['planned_cells']} planned, {totals['not_run']} not run, "
                  f"{totals['dropped_cells']} dropped by a deviation"},
        {"check": "one scorer version per number, or each labelled",
         "shows": ", ".join(made["scorers"])},
        {"check": "a read pair for each kind of comparison (the pilot's process, not superiority)",
         "shows": f"{told['pairs']} read of {told['pairs_listed']} listed; "
                  f"{len(told.get('missing') or [])} missing"},
        {"check": "no open correctness fault that could turn a conclusion",
         "shows": ", ".join(open_correctness) or "none"},
        {"check": "the evidence is archived, backed up and restored once",
         "shows": "python -m logos_eval.archive <batch> --backup <dir>, then the verify command"},
        {"check": "an independent review done and its findings handled",
         "shows": "not recorded by the bench: the person records it"},
    ]  # fmt: skip


def text_of(made: Json) -> str:
    out = [f"# Batch {made['batch']}", ""]
    if made.get("reanalysis"):
        out += [f"**{made['reanalysis']}**", ""]
    defined = made["manifest"]["files"].get("eval/metrics.md", "not found")[:16]
    explore = made["inference"] != DESCRIPTIVE
    conditions = pilot_conditions(made)
    verdict = overall(conditions)
    out += [opening(made, verdict), ""]
    out += [f"## {SECTIONS[0]}", "", made.get("question") or "", "",
            f"Inference level: **{made['inference']}**. "
            + ("Counts, n and the exact 95% interval (Clopper-Pearson) only: no bootstrap, ICC "
               "or runs still needed, as n is too small; every reading is labelled descriptive. "
               if not explore else "")
            + "Every run of the batch's ledger is counted, failed ones included; open runs are "
            "listed apart. Runs of different platform versions are never pooled: every table is "
            "cut by `platform`. Each row names its source: `task bench -- trace <run> <event or "
            f"key>` follows it back. Metric definitions: `eval/metrics.md` (sha256 `{defined}`).",
            ""]  # fmt: skip
    out += [f"- {k}: {v}" for k, v in (made.get("protocol") or {}).items()] + [""]
    judged = (made["manifest"].get("judged_by") or {}).get("digest", "not found")
    out += [f"Judged by the code `{judged}`: one digest of every file that can change a verdict "
            f"of this report ({', '.join(JUDGED_BY)}; each hash in manifest.json `judged_by`). "
            f"Scorer versions used (`scorer` of each score file): {', '.join(made['scorers'])}. "
            "Each run names its score file in `data/runs.csv`; old and new scores are kept side "
            "by side and never pooled unlabelled.", ""]  # fmt: skip
    out += ["What `valid` covers: a valid product passed the checks this bench performs, not every "
            "rule of D2. For each kind, the D2 rules its scorer reads and the ones it does not "
            "(`logos_eval.batch.d2_coverage`):", ""]  # fmt: skip
    out += _table(made["d2_coverage"], ["kind", "rules read", "rules not read",
                                        "claim not above evidence"])  # fmt: skip
    out += ["", "What this batch can and cannot tell:", ""]
    out += _table(claims(made), ["claim", "risk to the user", "case that could refute it",
                                 "this batch"])  # fmt: skip
    out += [""]
    out += _table(made["versions"], ["platform", "commits", "runs"])
    out += ["", f"## {SECTIONS[1]}", "",
            "What each Workspace is measured by, against what, paired how, by which statistic "
            "and mark; the last column is where the two arms differ, from read pairs only.",
            ""]  # fmt: skip
    out += _table(made["methods"], list(made["methods"][0]))
    totals = made["plan_totals"]
    out += ["", "The planned matrix (case x arm x repetition, the batch file's `matrix`) against "
            f"what ran: {totals['planned_cells']} planned cells, {totals['dropped_cells']} "
            f"dropped by a deviation, {totals['not_run']} planned cells not run, "
            f"{totals['runs_started']} runs started, {totals['extra_runs']} extra runs, "
            f"{totals['cases']} cases, {totals['clusters']} clusters (source tables); estimate "
            f"{totals['estimate_usd']} USD for the planned cells.", ""]  # fmt: skip
    if made["plan"]:
        out += _table(made["plan"], ["cell", "table", "state", "runs_started", "runs", "actual",
                                     "estimate_usd", "deviation", "not_run_reason"])  # fmt: skip
    else:
        out += ["The batch file has no matrix: planned cells cannot be told."]
    if made["open_runs"]:
        out += ["", "Runs still open in the ledger (started, no product yet; not counted):", ""]
        out += _table(made["open_runs"], ["ticket", "arm", "desk", "opened", "cap_usd"])
    out += ["", "Runs by table and kind of run, read from each run.json and the case's key:", ""]
    out += _table(made["allocation"], list(made["allocation"][0]))
    out += ["", "Configuration of each platform version and arm, from run.json:", ""]
    out += _table(made["configuration"], _keys(made["configuration"]))
    prices = made["prices"]["usd_per_million_tokens"]
    out += ["", f"Two prices, one table (USD per million tokens: input {prices['input']}, cached "
            f"input {prices['cached']}, output {prices['output']}; sha256 "
            f"`{made['prices']['sha256'][:16]}`). `usd`: every input token at the input price, "
            "the upper bound that caps and approvals use. `usd_cached`: cached input tokens at "
            "the cached price, the one every comparison uses.", ""]  # fmt: skip
    out += [f"## {SECTIONS[2]}", "", "Every run of each arm, whatever "
            "became of it (`not judged`: no truth, no answer asked, or no reader yet):", ""]
    top = headline(made["runs"])
    out += _table(top, list(top[0])) if top else []
    told = before_and_now(made["runs"])
    late = sum(x["verdict"] == "stopped" and not x["verdict_earlier"] for x in made["runs"])
    out += ["", "The verdict reads the answer a run hands in, never the words of its report, for "
            "either arm; only a plain agent that claims nothing is asked whether its report "
            "refuses.", "",
            *[f"- {x['run']}: {BY_HAND[x['run']]}; it stays counted." for x in made["runs"]
              if x["run"] in BY_HAND], "",
            "The same runs by the rule before 2026-12-26 and by today's:", "",
            *(_table(told, list(told[0])) if told else []), "",
            f"{late} runs `stopped` now were never scored before.", ""]  # fmt: skip
    out += ["",
            "Three states of each run, never merged: `execution` (completed; stopped for a "
            "measured reason; failed by a bench or platform fault, still in N), `integrity` "
            "(pass: every rule that applies to the run's kind was read and held; fail: a verified "
            "breach, named; not verified: a rule that applies was not read and no breach seen), "
            "`quality` of the product the run was meant to make (right; wrong; undecided: an "
            "interval that settles nothing, no false claim; not verified: a core check of the "
            "kind (`logos_eval.batch.CORE`) has no verdict; not scorable, with why). `verdict` is "
            "of the rule of 2026-12-26 (`eval/metrics.md`), `verdict_earlier` the last one of the "
            "rule before it. `verdict` is that of the run's main answer, the first on the sealed "
            "rows, else the first, for every arm. "
            f"`{scores.NOT_RESCORED}`: no score by the rule yet. "
            "`notes`: rows left out, plan fields code does not read and early looks at the sealed "
            "outcome; they change no verdict. "
            "`role`: the run's place in the matrix (primary, or extra with why).", ""]  # fmt: skip
    out += _table(made["runs"], ["run", "platform", "kind", "table", "cell", "role", "execution",
                                 "execution_why", "integrity", "integrity_why", "quality",
                                 "quality_why", "goal", "goal_why", "claim_level", "experiment",
                                 "valid", "verdict", "verdict_earlier",
                                 "notes", "trace"])  # fmt: skip
    out += ["", "Every judged answer, by arm: the share of 95% intervals that hold the truth, and "
            "the answers that say less than their interval settles (open, never right).", ""]
    out += _table(made["answers_told"], ["arm", "rule", "answers judged",
                                         "interval holds the truth",
                                         "says less than its interval settles",
                                         "verdicts"])  # fmt: skip
    out += ["", "Operations rates over the primary runs: completion, scorable and "
            "valid each over N, the primary runs started in the group (the first run of each "
            "planned cell); beside N the planned cells and cells not run of the kind (the whole "
            "batch), the extra runs of the group (counted apart, below), cases and clusters. "
            f"`{LOGOS_KINDS}` pools LOGOS's kinds only: the headline reads it; "
            f"`{ALL_KINDS}` adds the plain agent's primary runs. Scorable: every core check read "
            "has a verdict and integrity is known (pass or fail). Valid: completed, readable, "
            "integrity pass, every core check met and the case's goal met (`goal`: a case that "
            "asks for a confirmation is met only at the confirmation level). `scorable among "
            "completed` is conditional on completion and is not a rate of the plan. A rate over "
            "the runs started is not a rate over the plan while cells are not run. Each row's "
            "runs are in `data/operations.csv` (`run_ids`).", ""]  # fmt: skip
    ops = ["platform", "kind", "metric", "n", "of", "estimate", "low", "high", "N",
           "planned_cells", "not_run", "extra_runs", "cases", "clusters", "label"]  # fmt: skip
    out += _table(made["operations"], ops)
    out += ["", "Extra runs (a later run of a cell, or a run on a dropped cell or on no cell), "
            "counted apart and never in N:", ""]  # fmt: skip
    out += (_table(made["operations_extra"], ["platform", "kind", "metric", "n", "of", "estimate",
                                              "low", "high", "cases", "clusters"])
            if made["operations_extra"] else ["No extra run."])  # fmt: skip
    out += ["", "The plain agent's runs, in their own table (never in LOGOS's rates):", ""]
    out += (_table(made["operations_plain"], ["platform", "runs", "metric", "n", "of",
                                              "estimate", "low", "high", "cases", "clusters"])
            if made["operations_plain"] else ["No plain agent run."])  # fmt: skip
    out += ["", "The main measure of the small batch, kept as frozen: runs that give a product the "
            "scorer can grade, over every run of the kind. Each table first, then all tables. "
            "Fewer than "
            f"{stats.STRONG_TABLES} tables behind a number: {PRELIMINARY}.", ""]  # fmt: skip
    out += [f"- {k}: {d}" for k, d in KINDS.items()]
    out += [""]
    main_keys = ["platform", "kind", "table", "n", "of", "estimate", "low", "high", "tables"]
    if explore:
        main_keys += ["bootstrap_low", "bootstrap_high", "icc"]
    out += _table(made["main"], [*main_keys, "label"])
    out += ["", f"## {SECTIONS[3]}", "", "Each Workspace's card, each platform version apart "
            "(seconds: N, median, range and total):", ""]  # fmt: skip
    out += _table(made["workspaces"], ["platform", "workspace", "runs", "usd", "usd_cached",
                                       "cached_share", "seconds_n", "seconds_median",
                                       "seconds_min", "seconds_max", "seconds_total",
                                       "verdicts", "quality"])  # fmt: skip
    out += ["", "Quality properties with at least one run counted. False confirmation and power "
            "count once per run over its locked claims: `n`/`of` over the runs that can be told, "
            "`N` the runs started, `u` the runs whose decisive evidence is lost, and the bounds "
            f"[`lowest`, `highest`] = [x/N, (x+u)/N] ({stats.BOUNDS_NOTE}). `runs`: primary "
            "runs, or extra runs apart, never pooled; `kind`: end to end and Design to Execution "
            "are two scopes, never pooled. `usd_cached`: the runs of that row's denominator only. "
            "Power counts a run only with integrity pass and a confirmed answer fully right. "
            "Coverage counts one interval per study and level, the primary one (the first the "
            "package lists at that level), each level apart, beside the share of packages with "
            "a confirmation interval. The others are under Limits:",
            ""]  # fmt: skip
    measured = [r for r in made["comparison"] if r["of"] or r.get("N")]
    prop_keys = ["platform", "arm", "runs", "kind", "table", "property", "n", "of", "estimate",
                 "low", "high", "N", "u", "lowest", "highest", "reading", "usd_cached",
                 "label"]  # fmt: skip
    if explore:
        prop_keys += ["tables", "bootstrap_low", "bootstrap_high", "icc", "runs_still_needed"]
    out += _table(measured, prop_keys) if measured else ["None."]
    again = made["reproduction"]
    out += ["", f"Reproduction, per package: {again['n']}/{again['of']} packages gave every "
            "required output back"
            + ("; failures: " + "; ".join(f"{r} ({w})" for r, w in again["failures"])
               if again["failures"] else "")
            + ("; not checked to the end: " + "; ".join(
                f"{r} ({w})" for r, w in again["not_finished"]) if again["not_finished"] else "")
            + ".", ""]  # fmt: skip
    p3 = made["pass3"]
    out += [f"pass^3: {p3['pass3']}" + (f" ({p3['why']})" if p3.get("why") else "")
            + "".join(f"; {case}: its runs are not repetitions of one another, they differ in "
                      f"{what}" for case, what in (p3.get("cases_mixed") or {}).items())
            + ".", ""]  # fmt: skip
    if made["person_left"]:
        out += ["Runs whose simulated person left its folder are no sound experiment: they stay "
                "in N, as not scorable and not told (u), and add no event and no interval above. "
                "What their products would change:", ""]  # fmt: skip
        out += [*_table(made["person_left"], ["platform", "arm", "runs", "kind", "number",
                                              "with them", "without them", "affected runs",
                                              "which"]), ""]  # fmt: skip
    out += [
        "Question criteria, both kept: `quality` by today's criteria (a confirmation on "
        "unseen rows is true while the sealed part is intact; a rival only when the case asks "
        "for one; decided by the person on 2026-12-21, reanalysis), `quality_prereg5` by the "
        "criteria the batch was frozen with, on the score it was first reported with.",
        "",
    ]
    asked = [x for x in made["runs"] if x.get("quality") != x.get("quality_prereg5")
             or x.get("kind") == "question only"]  # fmt: skip
    out += _table(asked, ["run", "kind", "quality", "quality_why", "quality_prereg5",
                          "quality_prereg5_why"]) if asked else ["No run."]  # fmt: skip
    out += ["", "Old against new scorer: each verdict or check that changed between the score "
            "the batch was first reported with and the newest, and the rule that changed it.",
            ""]  # fmt: skip
    out += (_table(made["scorer_changes"], ["run", "what", "old", "new", "rule", "old_scorer",
                                            "new_scorer"])
            if made["scorer_changes"] else ["No verdict changed."])  # fmt: skip
    if made.get("changes_since"):
        held = made["changes_since"]
        out += ["", f"Against the previous report (`{held['previous']}`): each run's quality, "
                "integrity, goal, valid or verdict that changed, and the rule that changed it.",
                ""]  # fmt: skip
        out += (_table(held["rows"], ["run", "what", "old", "new", "rule"]) if held["rows"]
                else ["No run's state changed."])  # fmt: skip
    out += ["", "This rescore: each verdict, severe error or integrity that changed between the "
            "score before the newest (what the previous report read) and the newest, with the "
            "rule that changed it.", ""]  # fmt: skip
    out += (_table(made["rescore_changes"], ["run", "what", "old", "new", "rule", "old_scorer",
                                             "new_scorer"])
            if made["rescore_changes"] else ["No verdict changed."])  # fmt: skip
    out += ["", "Each Workspace's product, graded by code from the product and the case's key. A "
            "Workspace that handed on is graded even when the run stopped later. Process rows are "
            "in section 7.", ""]  # fmt: skip
    out += _table(
        [r for r in made["quality"] if not r["check"].startswith("process: ")],
        ["run", "workspace", "check", "state", "why", "source"],
    )
    for j in made["end_to_end"]:
        out += ["", f"### End to end: {j['run']}", "",
                f"Ended `{j['ended']}`, {j['usd']} USD ({j['usd_cached']} with cached tokens "
                f"at the cached price), {j['model_calls']} model calls, "
                f"{j['tool_calls']} tool calls, {j['questions_to_the_person']} questions to the "
                f"person; trace `{j['trace']}`.", ""]  # fmt: skip
        out += _table(j["workspaces"], ["workspace", "start", "end", "seconds", "source"])
        out += ["", "Where the time went, in seconds (" + j["note"] + "):", ""]
        out += _table([j["seconds"]], list(j["seconds"]))
        out += ["", "Phases entered:", ""]
        out += _table(j["phases"], ["workspace", "phase", "at"])
        out += ["", "USD by phase, each call where it started:", ""]
        out += _table(j["usd_by_phase"], ["workspace", "phase", "usd", "usd_if_cached_is_cheaper"])
        if j["why"]:
            out += ["", f"Why it ended: {j['why']}"]
    out += ["", f"## {SECTIONS[4]}", "", "Platform versions side by side (never pooled):", ""]
    out += _table(made["versions"], _keys(made["versions"]))
    told = made["pairs_told"]
    out += ["", "Planned pairs (each plain agent cell of the matrix and its LOGOS cell): what ran "
            "on each side and whether each side completed. A pair is read only when the scorer "
            "grades both sides and the plain agent called its model; any other pair is missing, "
            "with its reason, and is never a win for either side. Sign: positive is LOGOS "
            "better (an error rate is the comparator minus LOGOS, a success rate LOGOS minus "
            "the comparator).", ""]  # fmt: skip
    out += (_table(made["planned_pairs"], ["plain_cell", "state", "logos_runs", "plain_runs",
                                           "logos_completed", "plain_completed", "pair",
                                           "why_missing"])
            if made["planned_pairs"] else ["The matrix plans no pair."])  # fmt: skip
    if made["pairs"]:
        was = told["earlier"]
        out += ["", f"Pairs listed by the plain agent's runs: {told['pairs']} read of "
                f"{told['pairs_listed']}; right only with LOGOS {told['right_only_with_logos']}, "
                f"right only with the plain agent {told['right_only_with_plain_agent']}, "
                f"{told.get('different_level_of_evidence', 0)} at different levels of evidence, "
                f"(described, not tested). By the earlier rule: {was['pairs']} read, right only "
                f"with LOGOS {was['right_only_with_logos']}, only with the plain agent "
                f"{was['right_only_with_plain_agent']}, difference "
                f"{was.get('logos_minus_plain', 'not computed')}. "
                f"{told.get('descriptive_only', 0)} read pairs were "
                "not shown to be planned before a result and are descriptive only.",
                ""]  # fmt: skip
        out += ["The primary pairs whose both sides started, like with like on right, valid and "
                "goal (a pair whose two answers are at different levels of evidence, such as an "
                "exploration against a confirmation or an undecided answer against a decided "
                "one, or a pair where one side gave no answer, is counted apart for right, never "
                "as a win):", ""]  # fmt: skip
        out += _table(made["pair_table"], ["axis", "rule", "pairs", "both", "LOGOS only",
                                           "plain agent only", "neither", *APART])  # fmt: skip
        out += [""]
        if told.get("missing"):
            out += ["Missing pairs:", ""]
            out += _table(told["missing"], ["plain_run", "logos_run", "why"])
            out += [""]
        if "logos_minus_plain" in told:
            out += [f"LOGOS right minus plain agent right {told['logos_minus_plain']} (bootstrap "
                    f"over {told['tables']} tables, {told['low']} to {told['high']}); "
                    f"{stats.read_difference(told['low'])}, read against no margin"
                    + (f", {told['label']}" if told["label"] else "") + ".", ""]  # fmt: skip
        else:
            out += ["Paired difference of right answers: not computed (no read pair paired "
                    "before its result, or a descriptive batch). No non-inferiority margin is "
                    "read on correctness.", ""]  # fmt: skip
        out += _table(made["pairs"], list(made["pairs"][0]))
    if made["against_full"]:
        out += ["", "Each arm against the whole platform: token gaps beside price gaps.", ""]
        out += _table(made["against_full"], _keys(made["against_full"]))
    out += ["", f"## {SECTIONS[5]}", ""]
    money = made["budget"]
    if money["ledger"] is None:
        out += [f"No ledger of spending: {LEDGERS.name}/{made['batch']}.json is not there.", ""]
    else:
        out += [f"From `{money['ledger']}`, at list price (every input token at the input "
                "price), runs still open included:", ""]  # fmt: skip
        out += _table([money], ["target_usd", "safe_usd", "spent_usd", "over_target_usd",
                                "passed_target_at", "runs"])  # fmt: skip
        out += [""]
    out += ["Each run's tokens and price. `usd` and `usd_cached` count the measured Workspaces "
            "only; `usd_with_setup` is run.json's total, the Workspaces that only set up the "
            "input included (what the ledger counts).", ""]  # fmt: skip
    out += _table(made["runs"], ["run", "platform", "kind", "input_tokens", "cached_tokens",
                                 "output_tokens", "cached_share", "usd", "usd_cached",
                                 "usd_with_setup"])  # fmt: skip
    out += ["", "Each kind of run read as software, one column a kind and version. `n` is how many "
            "runs kept the figure: an empty cell was not kept, and is never 0. `finished` is an "
            "ending, not a valid package. The same rows by the size of the table and by how many "
            "runs were open at once are in `data/software.csv`.", ""]  # fmt: skip
    turned = software.turned(made["software"])
    out += _table(turned, _keys(turned)) if turned else ["No run."]
    out += ["", "Seconds at five levels: run, Workspace, phase, model call (by Workspace and "
            "role; `person` is the person the bench plays), tool (by name). Each row: N, median, "
            f"observed range and total; tail percentiles only from n={latency.SMALL}, labelled "
            "descriptive. The raw values are in `data/latency_values.csv`.", ""]  # fmt: skip
    out += (_table(made["latency"], ["level", "group", "cut", "n", "median", "min", "max",
                                     "total", "p90", "p95", "p99", "note"])
            if made["latency"] else ["No timed run."])  # fmt: skip
    out += ["", "Where each run's wall time went, in seconds: model inference, tool calls, "
            "retries (calls that did not succeed), waiting for the simulated person, and the "
            "critics' turns. The person's time is not the system's; model and tool time overlap "
            "the critics'. `not_told_apart` is at least what the parts leave of the wall "
            "(polling, the platform's own work, a retry the record does not show): it is not "
            "attributed to LOGOS's reasoning.", ""]  # fmt: skip
    out += _table(made["latency_split"], ["run", "kind", "cuts", "wall", "model", "tools",
                                          "retries", "waiting_for_the_person",
                                          "waiting_for_critics", "not_told_apart"])  # fmt: skip
    out += ["", f"## {SECTIONS[6]}", "", "Why runs stopped or failed:", ""]
    out += _table(made["failure_causes"], ["platform", "execution", "cause", "runs", "which"]) \
        if made["failure_causes"] else ["None."]  # fmt: skip
    out += ["", "Where agents spent effort for nothing, each Workspace (`handoff faults`: what "
            "Question handed on that the locked plan changed or dropped with no person asking):",
            ""]  # fmt: skip
    out += _table(made["diagnosis"], _keys(made["diagnosis"]))
    classes = Counter(f.get("cause_class") or "not set" for f in made["faults"])
    out += ["", "The improvement log (`eval/faults.jsonl`), by cause class: "
            + ", ".join(f"{k} {n}" for k, n in sorted(classes.items()))
            + ". `supported_state` is the state the fault's evidence backs (found: what and "
            "evidence; diagnosed: a studied cause; fixed: the version with the fix; verified: "
            "the regression case with its before and after); `state_missing` says what a "
            "claimed state lacks.", ""]  # fmt: skip
    out += _table(made["faults"], ["id", "state", "supported_state", "state_missing", "severity",
                                   "cause_class", "arose_in", "shows_in", "fix_version",
                                   "regression_case", "before", "after"])  # fmt: skip
    out += ["", "Product fixes seen in the LOGOS runs, read from the records by code "
            "(`logos_eval.fixes_seen`): a run that never met a fix's situation shows nothing of "
            "it and is listed as not observed, never as working (each run in "
            "data/fixes_seen_runs.csv).", ""]  # fmt: skip
    out += _table(made["fixes_seen"], ["fix", "expected event", fixes_seen.WORKING,
                                       fixes_seen.FAILING, fixes_seen.NOT_OBSERVED])  # fmt: skip
    out += ["", f"## {SECTIONS[7]}", "", "### Limits", ""]
    out += _table(made["limits"], ["kind", "what", "bound", "why"])
    out += ["", "### Conclusion", ""]
    out += _conclusion(made)
    out += ["", "### Next decisions", ""]
    out += _next(made)
    out += [
        "",
        "### Freeze decision",
        "",
        f"Overall verdict for the locked scope (the pilot's exit conditions): **{verdict}**. "
        "Pass needs every condition supported; one failed condition fails it, whatever any "
        "other metric shows; otherwise insufficient evidence. No mark was registered for "
        "the pilot's rates, so they are reported at their observed level only.",
        "",
    ]
    out += _table(conditions, ["condition", "reading", "evidence", "not checked"])
    out += ["", "What a reviewer checks before the person decides; this report does not decide "
            "it:", ""]  # fmt: skip
    out += _table(freeze_checklist(made), ["check", "shows"])
    if made.get("regeneration"):
        held = made["regeneration"]
        same = all(r["same"] for r in held["rows"])
        out += ["", "### Regenerated from another copy of the evidence", "",
                f"This report against the one made from `{held['other']}` (the same code, the "
                "evidence restored from the archive and scored again there): "
                + ("every row agrees." if same else "rows that differ are named.")
                + " A score file's name holds the time it was written, so it is not compared; "
                "its scorer version and verdict are.", ""]  # fmt: skip
        out += _table(held["rows"], ["what", "this copy", "other copy", "same", "differ"])
    count = len(made["manifest"]["files"])
    out += ["", f"Manifest: {count} files, hashes in manifest.json.", ""]
    return "\n".join(out) + "\n"


#: the data tables of a report, each one CSV
DATA = ("allocation", "runs", "main", "operations", "operations_extra", "operations_plain",
        "comparison", "workspaces", "quality", "rescore_changes",
        "diagnosis", "failure_causes", "faults", "limits", "pairs", "methods", "configuration",
        "versions", "software", "latency", "latency_split", "latency_values", "plan",
        "planned_pairs", "open_runs", "scorer_changes", "pair_table", "d2_coverage",
        "fixes_seen_runs", "person_left", "answers_told")  # fmt: skip


def write_csv(path: Path, rows: list[Json], names: list[str] | None = None) -> None:
    names = names or sorted({k for r in rows for k in r})
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=names)
        out.writeheader()
        for r in rows:
            out.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict | list)
                          else v for k, v in r.items()})  # fmt: skip


def _rows_at(folder: Path, name: str) -> list[Json]:
    path = folder / "data" / name
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


#: what a regenerated report must give again, run by run
RUN_FIELDS = ("role", "platform", "scorer", "verdict", "execution", "integrity", "quality",
              "goal", "valid", "usd_with_setup")  # fmt: skip


def regeneration(mine: Path, other: Path) -> list[Json]:
    """This report's data against another report of the same batch made from another copy of
    the evidence (an archive restored): the run set, each run's role, versions and verdicts, the
    denominators and the key numbers. Each row says whether the two copies agree, and where not,
    which runs or rows differ."""
    out = []

    def told(what: str, here: Any, there: Any, differ: list[str]) -> None:
        out.append({"what": what, "this copy": here, "other copy": there,
                    "same": not differ, "differ": ", ".join(differ[:12])})  # fmt: skip

    a = {r["run"]: r for r in _rows_at(mine, "runs.csv")}
    b = {r["run"]: r for r in _rows_at(other, "runs.csv")}
    told("run set", f"{len(a)} runs", f"{len(b)} runs", sorted(set(a) ^ set(b)))
    for field_ in RUN_FIELDS:
        differ = sorted(r for r in set(a) & set(b) if a[r].get(field_) != b[r].get(field_))
        told(f"each run's {field_}", f"{len(a)} runs", f"{len(b)} runs", differ)
    keyed = {
        "operations.csv": ("platform", "kind", "runs", "metric"),
        "operations_extra.csv": ("platform", "kind", "runs", "metric"),
        "operations_plain.csv": ("platform", "runs", "metric"),
        "comparison.csv": ("platform", "arm", "runs", "kind", "table", "property"),
        "versions.csv": ("platform",),
        "pairs.csv": ("plain_run",),
        "planned_pairs.csv": ("plain_cell",),
        "plan.csv": ("cell",),
    }
    for name, key in keyed.items():
        here = {tuple(r.get(k) for k in key): r for r in _rows_at(mine, name)}
        there = {tuple(r.get(k) for k in key): r for r in _rows_at(other, name)}
        differ = sorted(" / ".join(map(str, k)) for k in set(here) | set(there)
                        if here.get(k) != there.get(k))  # fmt: skip
        told(name.removesuffix(".csv"), f"{len(here)} rows", f"{len(there)} rows", differ)
    for name in ("pairs_told.json", "plan_totals.json", "reproduction.json", "pass3.json"):
        here, there = (_read(f / "data" / name) for f in (mine, other))
        told(name.removesuffix(".json"), "kept", "kept" if there is not None else "missing",
             [] if here == there else [name])  # fmt: skip
    files = [(_read(f / "manifest.json") or {}).get("files") or {} for f in (mine, other)]
    told(
        "manifest: every file the batch stands on",
        f"{len(files[0])} files",
        f"{len(files[1])} files",
        sorted(k for k in set(files[0]) | set(files[1]) if files[0].get(k) != files[1].get(k)),
    )
    return out


#: what a report compares with the previous one, run by run
CHANGED_FIELDS = ("quality", "integrity", "goal", "valid", "verdict")
#: why a run's state moved between two reports, by the field and its new state
CHANGE_RULES = {
    ("quality", QUALITY_NOT_VERIFIED): "a core check of the kind has no verdict "
    "(logos_eval.batch.CORE): not verified, never right",
    ("quality", UNDECIDED): "an interval that settles nothing (right_but_open) is undecided, "
    "never wrong",
    ("goal", GOAL_NOT_MET): "an undecided answer misses the goal",
    ("integrity", INTEGRITY_FAIL): "a verified breach (a rule the rescore read)",
}


def changes_since(mine: list[Json], previous: Path) -> list[Json]:
    """Each run's state that moved since the previous report of the batch, with the rule that
    moved it: a changed verdict is explained, never silent."""
    before = {r["run"]: r for r in _rows_at(previous, "runs.csv")}
    out = []
    for line in mine:
        old = before.get(line["run"])
        if old is None:
            out.append({"run": line["run"], "what": "run", "old": "not in the previous report",
                        "new": "counted", "rule": "a run closed since"})  # fmt: skip
            continue
        moved = []
        for field_ in CHANGED_FIELDS:
            a, b = old.get(field_), str(line.get(field_))
            if a != b:
                rule = CHANGE_RULES.get((field_, line.get(field_)))
                if rule is None and field_ in ("valid", "verdict") and moved:
                    rule = f"follows the change of {', '.join(moved)}"
                moved.append(field_)
                out.append({"run": line["run"], "what": field_, "old": a, "new": b,
                            "rule": rule or "the scorer's or the report's code changed"})
    return out


def write(name: str, to: str | None = None, bundle: str | None = None,
          batch_file: Path | None = None, against: Path | None = None,
          previous: Path | None = None) -> Path:  # fmt: skip
    """The batch's Markdown and its data folder under ``.cache/bench/reports/<to or name>``. A
    folder already written is never written over: history is kept. With ``bundle``, the export
    bundle is written there too (an empty one: inside the report's folder), from the same data.
    Pointed at an archive copy (``BENCH_CACHE``) it reads the archive's newest ledger, and
    ``batch_file`` names the archived batch file. ``against``: another report of the batch,
    made from another copy of the evidence, compared with this one (``regeneration``)."""
    made = build(name, batch_file)
    if previous is not None:
        made["changes_since"] = {"previous": str(previous),
                                 "rows": changes_since(made["runs"], previous)}  # fmt: skip
    folder = REPORTS / (to or name)
    if (folder / "report.md").exists():
        raise FileExistsError(f"{folder} holds a report already: name a new folder with --to")
    (folder / "data").mkdir(parents=True, exist_ok=True)
    for key in DATA:
        rows = made[key]
        if not rows:
            continue
        # the allocation and the plan keep their columns in the order of the report
        write_csv(folder / "data" / f"{key}.csv", rows,
                  list(rows[0]) if key in ("allocation", "plan") else None)  # fmt: skip
    if made.get("changes_since"):
        write_csv(folder / "data" / "changes_since.csv", made["changes_since"]["rows"],
                  ["run", "what", "old", "new", "rule"])  # fmt: skip
    for key in ("end_to_end", "manifest", "reproduction", "pass3", "pairs_told", "plan_totals"):
        (folder / "data" / f"{key}.json").write_text(
            json.dumps(made[key], ensure_ascii=False, indent=1), encoding="utf-8"
        )
    (folder / "manifest.json").write_text(json.dumps(made["manifest"], indent=1), encoding="utf-8")
    # the fault catalogue the report read, its hash in the manifest
    (folder / "data" / "faults.jsonl").write_bytes(made["faults_bytes"])
    if against is not None:
        made["regeneration"] = {"other": str(against), "rows": regeneration(folder, against)}
        (folder / "data" / "regeneration.json").write_text(
            json.dumps(made["regeneration"], ensure_ascii=False, indent=1), encoding="utf-8"
        )
    text = text_of(made)
    (folder / "report.md").write_text(text, encoding="utf-8")
    if bundle is not None:
        from logos_eval import export

        export.bundle(made, text, folder, Path(bundle) if bundle else folder)
    return folder
