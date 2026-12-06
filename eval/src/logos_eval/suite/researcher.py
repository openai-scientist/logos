"""A simulated researcher who answers the questions of a run from what it knows.

It knows its own question (the exposure, the outcome, the population and the direction it
expects), the names of its table's columns, and, by its knowledge model, the order of some columns
against the exposure, the origin of the data and the smallest effect that matters in standard
deviations. It reads the structured fields of a question: its header, its option ids and labels,
its selection, and its data (at the lock, the plan's records, which it checks against what it
knows and objects to by id). It never matches a sentence of the system. The one thing it reads
inside the text of a question is the name of a column of its own table, an identifier it owns,
because several questions name their columns nowhere else.

When a question asks something it does not know, it says so. When a question gives no structured
way to give an answer it holds, it falls back to the nearest option and records what it could not
say. Every answer is logged with the knowledge it came from.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from logos_eval.e2e import TIMING_LINE

#: Option ids and headers on the wire that this researcher reads.
APPROVE, REJECT, OTHER = "approve", "reject", "other"
STATE, SKIP = "state", "skip"
ANSWER = "answer"
NOT_KNOWN = "unknown"
#: The options of the question that restates what the researcher said and asks to record it.
NOT_MEANT, RECORD = "not_meant", "record"
#: The actions the engines name on the questions this researcher answers, in any language.
TIMING = "experiment_design.confirm_timing"
MARGIN = "experiment_design.ask_margin"
PRIOR_LOOK = "experiment_design.record_prior_knowledge"
FORECAST = "experiment_design.record_student_forecasts"
DESCRIBE_COLUMNS = "dataset.describe_columns"
#: The action the Platform names on the question that asks to accept the final claim.
ACCEPT_CLAIM = "execution.accept_claim"
OUTCOME = "dataset.define_outcome"
CODES = "dataset.confirm_codes"
ORDER_BEFORE, ORDER_AFTER = "order_before", "order_after"
ORIGIN_ACTIONS = frozenset({"dataset.set_source_attributes", "dataset.set_provenance"})
#: Questions about what a column means or how its labels are ordered: the researcher knows the
#: answer, but the question shows the proposal only in its text.
MEANING_ACTIONS = frozenset(
    {
        DESCRIBE_COLUMNS,
        "dataset.set_dictionary_row",
        "dataset.confirm_key_meaning",
        "dataset.group_labels",
        "dataset.confirm_readings",
        "dataset.confirm_order",
        "dataset.encode_order",
    }
)
I_DO_NOT_KNOW = "I do not know this."


@dataclass
class Knowledge:
    """What the researcher knows beyond its question."""

    #: The order of some columns against the exposure: ``before`` or ``changed`` (the exposure
    #: could have changed it).
    orders: dict[str, str] = field(default_factory=dict)
    knows_origin: bool = False
    #: The smallest effect that matters, in standard deviations of the outcome per standard
    #: deviation of the exposure (two levels: between them); None when it has no value in mind.
    margin_sd: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "orders": dict(self.orders),
            "knows_origin": self.knows_origin,
            "margin_sd": self.margin_sd,
        }


def extent_of(frame: Any) -> dict[str, dict[str, Any]]:
    """The values of each column of a table: the labels of a column of text, the lowest and
    highest value of a numeric one."""
    found: dict[str, dict[str, Any]] = {}
    for name in frame.columns:
        values = frame[name].dropna()
        if values.dtype.kind in "iuf":
            found[str(name)] = {"low": float(values.min()), "high": float(values.max())}
        else:
            found[str(name)] = {"levels": sorted(map(str, values.unique()))}
    return found


def knowledge_from(truth: dict[str, Any], orders: str, *, origin: bool, margin_sd: float | None):
    """A knowledge model drawn from ``truth``: ``orders`` is ``none``, ``causes`` (the order of
    every common cause), ``after`` (every column the exposure changed) or ``all``."""
    placed = {
        c: info["order"]
        for c, info in truth["columns"].items()
        if info["order"] in ("before", "changed")
    }
    causes = set(truth["adjustment"]["required"])
    chosen = {
        "none": {},
        "causes": {c: w for c, w in placed.items() if c in causes},
        "after": {c: w for c, w in placed.items() if w == "changed"},
        "all": placed,
    }[orders]
    return Knowledge(orders=chosen, knows_origin=origin, margin_sd=margin_sd)


@dataclass
class Researcher:
    question: dict[str, Any]
    columns: list[str]
    knowledge: Knowledge
    origin: str
    #: Standard deviations of the outcome and the exposure, the units the researcher thinks in.
    outcome_sd: float
    exposure_sd: float
    #: The rows of its question: ``{"column", "keep"}``; no column means the whole table.
    population: dict[str, Any] = field(default_factory=lambda: {"column": None, "keep": []})
    #: The values of its table's columns (``extent_of``): it brought the table and knows them.
    extent: dict[str, dict[str, Any]] = field(default_factory=dict)
    log: list[dict[str, Any]] = field(default_factory=list)
    #: What it said at its last objection at the lock, which the next "this is what I understood"
    #: question asks it to confirm: ``text``, and for a column's order its ``subject`` and ``word``.
    objected: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_truth(
        cls, truth: dict[str, Any], knowledge: Knowledge, extent: dict[str, dict[str, Any]]
    ) -> Researcher:
        estimand = truth["estimand"]
        return cls(
            question=truth["question"],
            columns=list(truth["columns"]),
            knowledge=knowledge,
            origin=truth["origin"],
            outcome_sd=estimand["outcome_sd"],
            exposure_sd=estimand["exposure_sd"],
            population=dict(truth["population"]),
            extent=extent,
        )

    def keeps_every_row(self, rule: dict[str, Any]) -> bool:
        """Whether a row rule of a ``rows_kept`` record (``variable`` with ``levels`` or ``min``
        and ``max``) keeps every row of the table. A column whose values it does not know, or a
        rule it cannot read, counts as leaving rows out."""
        known = self.extent.get(str(rule.get("variable")))
        if known is None:
            return False
        levels = rule.get("levels")
        if levels:
            return set(known.get("levels") or [None]) <= set(map(str, levels))
        low, high = rule.get("min"), rule.get("max")
        if "low" not in known or (low is None and high is None):
            return False
        return (low is None or low <= known["low"]) and (high is None or high >= known["high"])

    # -- reading a question ------------------------------------------------------------------

    def named(self, text: str) -> list[str]:
        """The columns of the table that ``text`` names, as whole identifiers."""
        return [c for c in self.columns if re.search(rf"(?<![\w]){re.escape(c)}(?![\w])", text)]

    def _teach_back(self) -> str:
        q = self.question
        return (
            f"The result tells how {q['outcome']} differs with {q['exposure']} among "
            f"{q['population_words']}, under the plan's adjustment; it does not show that one "
            "causes the other."
        )

    def _margin_text(self) -> str:
        assert self.knowledge.margin_sd is not None
        per = 1.0 if self.question["form"] == "two_groups" else self.exposure_sd
        return f"{self.knowledge.margin_sd * self.outcome_sd / per:.3g}"

    # -- answering -----------------------------------------------------------------------------

    def answer(self, gate: dict[str, Any], stage: str) -> dict[str, Any] | None:
        """The body of the answer to ``gate`` of ``stage``, or ``None`` when it holds none; the
        answer is logged."""
        body, knowledge, could_not = self._decide(gate, stage)
        if body is None:
            knowledge = "no answer from what it knows and the question declares no usable default"
            could_not = could_not or knowledge
        options = [o.get("option_id") for o in gate.get("options") or []]
        self.log.append(
            {
                "stage": stage,
                "gate_id": gate.get("gate_id"),
                "header": gate.get("header") or "",
                "options": options,
                "prompt_chars": len(gate.get("prompt") or ""),
                "answer": body,
                "knowledge": knowledge,
                "could_not": could_not,
            }
        )
        return body

    def _decide(
        self, gate: dict[str, Any], stage: str
    ) -> tuple[dict[str, Any] | None, str, str | None]:
        if gate.get("kind") != "question":
            return {"action": "approve"}, "a review of the stage's work: approved", None
        header = gate.get("header") or ""
        action = gate.get("action") or ""
        options = {o.get("option_id"): o for o in gate.get("options") or []}
        prompt = gate.get("prompt") or ""
        q = self.question
        if {STATE, SKIP} <= set(options):
            params = {
                "outcome": q["outcome"],
                "exposure": q["exposure"],
                "direction": q["direction"],
                "topic": f"{q['exposure']} and {q['outcome']}",
                "question": q["text"],
                "why": "this is the question the study was set up to answer",
            }
            return {"action": "answer", "option_id": STATE, "params": params}, "own question", None
        if {NOT_MEANT, RECORD} <= set(options):
            return self._confirm_reading(prompt)
        if action == TIMING and ANSWER in options:
            # the gate shows at most a few hundred characters: a list line cut short still starts
            # with its column, and the option that takes the proposed orders names the columns
            # it proposes
            starts = [
                c
                for line in prompt.split("\n")
                if line.startswith("- ")
                for c in self.columns
                if re.match(rf"{re.escape(c)}(?!\w)", line[2:])
            ]
            proposed = self.named(
                " ".join(str(o.get("description") or "") for o in options.values())
            )
            listed = set(TIMING_LINE.findall(prompt)) | set(starts) | set(proposed)
            known = {c: w for c, w in self.knowledge.orders.items() if c in listed}
            pair = f"{q['exposure']} before {q['outcome']}"
            if pair in listed and (order := self.knowledge.orders.get(q["outcome"])):
                known[pair] = order
            if known:
                return (
                    {"action": "answer", "option_id": ANSWER, "params": known},
                    f"orders it knows: {known}",
                    None,
                )
            choice = REJECT if REJECT in options else OTHER
            return (
                {"action": "answer", "option_id": choice, "text": I_DO_NOT_KNOW},
                "knows the order of none of the columns asked",
                None,
            )
        if action == MARGIN:
            pair = {q["exposure"], q["outcome"]} <= set(self.named(prompt))
            if self.knowledge.margin_sd is None or not pair or OTHER not in options:
                said = {"action": "answer", "option_id": NOT_KNOWN}
                return (
                    said if NOT_KNOWN in options else self._recommended(gate),
                    "no margin in mind for this pair",
                    None,
                )
            return (
                {"action": "answer", "option_id": OTHER, "text": self._margin_text()},
                f"margin {self.knowledge.margin_sd} sd converted to the question's units",
                "the margin question states its unit only in its text: the researcher assumed "
                "outcome units per one unit of the exposure (two levels: between them)",
            )
        if action == CODES and NOT_KNOWN in options:
            # no task plants a missing code, so the researcher has no reading of one to give
            return (
                {"action": "answer", "option_id": NOT_KNOWN},
                "does not know whether a recorded value stands for a missing answer",
                None,
            )
        if action == OUTCOME and APPROVE in options:
            if q["outcome"] in self.named(prompt) or OTHER not in options:
                return self._recommended(gate), "its outcome is named", None
            return (
                {"action": "answer", "option_id": OTHER, "text": f"The outcome is {q['outcome']}."},
                "its outcome is not the one named",
                None,
            )
        if action == PRIOR_LOOK and APPROVE in options:
            return (
                {"action": "answer", "option_id": APPROVE},
                "has not looked at this table: its rows are new",
                None,
            )
        if action == FORECAST and SKIP in options:
            return {"action": "answer", "option_id": SKIP}, "gives no forecast", None
        if action in ORIGIN_ACTIONS:
            if self.knowledge.knows_origin and OTHER in options:
                return (
                    {"action": "answer", "option_id": OTHER, "text": self.origin},
                    "knows the origin of the data",
                    None,
                )
            if OTHER in options:
                return (
                    {"action": "answer", "option_id": OTHER, "text": I_DO_NOT_KNOW},
                    "does not know the origin of the data",
                    None,
                )
        records = [r for r in (gate.get("data") or {}).get("records") or [] if isinstance(r, dict)]
        if records and OTHER in options and (wrong := self._contradicted(records)):
            said = " ".join(f"{r['id']}: {words}" for r, words in wrong)
            self.objected = [
                {
                    "text": words,
                    "subject": r.get("subject") if r.get("kind") == "column_time" else None,
                    "word": "after"
                    if self.knowledge.orders.get(r.get("subject")) == "changed"
                    else "before",
                }
                for r, words in wrong
            ]
            return (
                {"action": "answer", "option_id": OTHER, "text": said},
                f"records that contradict what it knows: {[r['id'] for r, _ in wrong]}",
                None,
            )
        if {ORDER_BEFORE, ORDER_AFTER} <= {str(i).split(":", 1)[0] for i in options}:
            return self._order_at_lock(options)
        if records and APPROVE in options:
            return (
                {"action": "answer", "option_id": APPROVE, "text": self._teach_back()},
                f"checked {len(records)} records of the plan against what it knows",
                None,
            )
        if gate.get("action") == ACCEPT_CLAIM and APPROVE in options:
            return (
                {"action": "answer", "option_id": APPROVE, "text": self._teach_back()},
                "accepts the claim with its own teach-back",
                "the claim question carries the claim only in its text: the researcher could not "
                "check its direction and size against what it expects",
            )
        if action in MEANING_ACTIONS:
            return (
                self._recommended(gate),
                "nearest option: the recommended one",
                f"the {action} question shows the proposal only in its text: the researcher "
                "could not check it against the meaning it knows",
            )
        if not header and stage == "experiment_design" and APPROVE in options:
            return (
                {"action": "answer", "option_id": APPROVE, "text": self._teach_back()},
                "approves an action of the agent with its own teach-back",
                "the approval carries no structured plan: the researcher could not check the "
                "adjustment set, the rows or the form of the exposure against what it knows",
            )
        return self._recommended(gate), "nearest option: the recommended one", None

    def _confirm_reading(self, prompt: str) -> tuple[dict[str, Any], str, str | None]:
        """The question that restates what the researcher said and asks to record it: ``record``
        unless the restatement puts a column on the other side of the exposure than it meant;
        ``not_meant`` then, and when it said nothing to restate. The gate shows a few hundred
        characters, so a line it cut off cannot contradict it. The only words it reads are the
        column's name and the order words it said itself."""
        objected, self.objected = self.objected, []
        if not objected:
            return (
                {"action": "answer", "option_id": NOT_MEANT},
                "it said nothing at the lock that this reading could be of",
                None,
            )
        for said in objected:
            if said["subject"]:
                # the line of the reading that names the column, without the words it quotes
                line = next((x for x in prompt.split("\n") if said["subject"] in x), "")
                line = re.sub(r"\"[^\"]*\"", "", line)
                opposite = "before" if said["word"] == "after" else "after"
                if re.search(rf"\b{opposite}\b", line) and not re.search(
                    rf"\b{said['word']}\b", line
                ):
                    return (
                        {"action": "answer", "option_id": NOT_MEANT},
                        f"the reading puts {said['subject']} {opposite}, it meant {said['word']}",
                        None,
                    )
        return (
            {"action": "answer", "option_id": RECORD},
            "the reading does not contradict what it said",
            None,
        )

    def _contradicted(self, records: list[dict[str, Any]]) -> list[tuple[dict[str, Any], str]]:
        """The records of the lock question's data that contradict what the researcher knows,
        each with its own words: a column the exposure changed in the adjustment set, a column
        placed against the order it knows, rows other than its population, and a pair of levels
        where it asks about more of the exposure."""
        q, orders, found = self.question, self.knowledge.orders, []
        # the researcher knows its own question only: the records of a hypothesis on another
        # exposure are not its to contradict
        others = {
            r.get("subject")
            for r in records
            if r.get("kind") == "estimand"
            and isinstance(r.get("value"), dict)
            and ((r["value"].get("exposure") or {}).get("variable") not in (None, q["exposure"]))
        }
        for r in records:
            if r.get("subject") in others:
                continue
            kind, value = r.get("kind"), r.get("value")
            if kind == "adjustment_set" and isinstance(value, list):
                changed = [c for c in value if orders.get(c) == "changed"]
                if changed:
                    found.append(
                        (r, f"{', '.join(changed)} changed with {q['exposure']}: leave it out.")
                    )
            elif kind == "column_time" and r.get("subject") in orders:
                known = orders[r["subject"]]
                if (known == "changed") != (value == "after"):
                    word = "after" if known == "changed" else "before"
                    found.append((r, f"{r['subject']} was recorded {word} {q['exposure']}."))
            elif kind == "rows_kept" and isinstance(value, dict):
                kept = [f for f in value.get("population") or [] if isinstance(f, dict)]
                rules = kept + [f for f in value.get("filters") or [] if isinstance(f, dict)]
                column = self.population.get("column")
                keep = sorted(map(str, self.population.get("keep") or []))
                # a question about the whole table: right when no rule leaves a row out (code
                # lists the compared groups even when they are every row)
                right = (
                    all(self.keeps_every_row(f) for f in rules)
                    if column is None
                    else any(
                        f.get("variable") == column
                        and sorted(map(str, f.get("levels") or [])) == keep
                        for f in kept
                    )
                )
                if not right:
                    found.append((r, f"the rows are {q['population_words']}."))
            elif kind == "exposure_form" and q["form"] == "trend" and value == "categorical":
                found.append((r, f"the question is about more {q['exposure']}, not two levels."))
        return found

    def _order_at_lock(self, options: dict[str, Any]) -> tuple[dict[str, Any], str, str | None]:
        """The lock that asks the order of the columns its answer rests on. A reply's id names
        its columns after a colon; an id without them leaves only its label to read them from."""
        could_not = None
        for option_id, option in options.items():
            head, _, tail = str(option_id).partition(":")
            if head not in (ORDER_BEFORE, ORDER_AFTER):
                continue
            named = [c for c in tail.split(",") if c]
            if not named:
                named = self.named(str(option.get("label") or ""))
                named = [
                    c
                    for c in named
                    if c not in (self.question["exposure"], self.question["outcome"])
                ]
                could_not = "the lock's order reply names its columns only in its label"
            word = "before" if head == ORDER_BEFORE else "changed"
            if named and all(self.knowledge.orders.get(c) == word for c in named):
                return (
                    {"action": "answer", "option_id": option_id},
                    f"knows {named}: {word}",
                    could_not,
                )
        return (
            {"action": "answer", "option_id": APPROVE, "text": self._teach_back()},
            "does not know the order of every column the lock names",
            could_not,
        )

    def order_replies(self, finding: dict[str, Any]) -> dict[str, str]:
        """Its reply to each order question of a conditional finding: the order it knows of the
        column (``before``, or ``after`` for a column the exposure changed), else ``unknown``. It
        never reads the agent's expectation."""
        word = {"before": "before", "changed": "after"}
        return {
            q["column"]: word.get(self.knowledge.orders.get(q["column"], ""), "unknown")
            for q in finding.get("questions") or []
        }

    def _recommended(self, gate: dict[str, Any]) -> dict[str, Any] | None:
        """The option the question declares as its default; ``None`` (no answer, the question
        stays open and the log says so) when it declares none that it offers. The first option is
        never a stand-in: at the lock it is the objection. A default that asks for typed words
        (``other``) is not an answer without them: the researcher says it does not know, or
        skips, when the question offers that, else types that it does not know, as a researcher
        who cannot answer would."""
        options = [o.get("option_id") for o in gate.get("options") or []]
        choice = gate.get("default_option_id")
        if choice == OTHER:
            choice = next((o for o in (NOT_KNOWN, SKIP) if o in options), None)
            if choice is None:
                return {"action": "answer", "option_id": OTHER, "text": I_DO_NOT_KNOW}
        return {"action": "answer", "option_id": choice} if choice in options else None
