"""The writing frame, built from the journal profile alone, and the join that checks it against the
argument."""

from types import SimpleNamespace

from logos_contract import InteractionMode
from logos_engine import Answer, AskLimitReached

from logos_writing.conventions import (
    Choices,
    choices_of,
    coverage,
    frame_rows,
    join_findings,
    resolved,
    writing_frame,
)
from logos_writing.feedback import Feedback
from logos_writing.journal import GENERIC, SlotTemplate
from logos_writing.settings import WritingSettings
from logos_writing.steps import common
from logos_writing.steps.frame import frame_checkpoint

SETTINGS = WritingSettings()


def _values(**chosen):
    return resolved(GENERIC, Choices(**chosen), SETTINGS)


def _st(type_, status="established"):
    return SimpleNamespace(type=type_, status=status)


def test_the_frame_of_the_generic_profile_says_it_follows_no_journal_yet():
    frame = writing_frame(GENERIC, _values())
    assert frame["profile"]["generic"] is True
    assert "no journal's instructions" in frame["profile"]["note"]
    assert [s["section_id"] for s in frame["sections"]] == [s.section_id for s in GENERIC.sections]
    abstract = next(r for r in frame["rules"] if r["item"] == "Abstract")
    assert abstract["value"].startswith("150–250 words") and abstract["why"] and abstract["source"]
    # Each convention of a section carries where it comes from.
    intro = next(s for s in frame["sections"] if s["section_id"] == "introduction")
    assert all(slot["source"] for slot in intro["slots"])


def test_only_choices_a_later_step_acts_on_are_offered():
    offered = {c.key: c.values for c in choices_of(GENERIC, _values())}
    assert set(offered) == {"structure", "heading_case", "interval_label", "numbers"}
    # LDR is told as telegraphed OCAR by every later step, so it is never a choice of its own.
    assert offered["structure"] == ["telegraphed OCAR", "OCAR"]


def test_the_generic_frame_keeps_every_rule_of_its_scorecard():
    rows = frame_rows(GENERIC, _values())
    assert rows and all(r.passed for r in rows)


def test_a_required_section_without_moves_or_a_convention_without_a_source_fails():
    sections = [s.model_copy() for s in GENERIC.sections]
    sections[0] = sections[0].model_copy(update={"moves": []})
    sections[1] = sections[1].model_copy(
        update={"slots": [SlotTemplate(name="x", moves=["x"], takes=["background"], source=" ")]}
    )
    profile = GENERIC.model_copy(update={"sections": sections})
    failed = {r.rule for r in frame_rows(profile, _values()) if not r.passed}
    assert failed == {"moves-of-required-sections", "every-convention-has-a-source"}


def test_an_edit_outside_the_frames_choices_is_refused_and_never_taken():
    taken, refused = Choices().merged(
        {"structure": "OCAR", "interval_label": "CL", "citation_style": "numeric"}
    )
    assert taken.structure == "OCAR" and taken.interval_label is None
    assert refused == [
        "interval_label: 'CL' is not allowed",
        "citation_style: not a choice of the frame",
    ]


def test_a_journals_rule_wins_over_the_researchers_choice():
    fixed = GENERIC.model_copy(update={"heading_case": "title"})
    values = resolved(fixed, Choices(heading_case="sentence"), SETTINGS)
    assert values["heading_case"] == "title"
    # A choice the journal fixes is not offered.
    assert "heading_case" not in {c.key for c in choices_of(fixed, values)}
    # The generic profile fixes no structure: the researcher's choice is taken.
    assert _values(structure="OCAR")["structure"] == "OCAR"
    measured = GENERIC.model_copy(update={"profile_id": "j1", "structure": "LDR"})
    assert resolved(measured, Choices(structure="OCAR"), SETTINGS)["structure"] == "LDR"


def test_the_join_finds_an_unplaced_statement_an_empty_move_and_no_cards_to_compare():
    statements = {
        "F1": _st("finding"),
        "C1": _st("conclusion"),
        "H3": _st("hypothesis", "deferred"),
    }
    findings = join_findings(GENERIC, statements, {"F1": "results", "C1": None}, cards=0)
    hard = [f for f in findings if f["kind"] == "H"]
    assert [(f["passed"], f["locator"], f["fix_at"]) for f in hard] == [(False, "C1", "frame")]
    empty = {
        f["locator"] for f in findings if f["rule"] == "every-move-has-content" and not f["passed"]
    }
    # No gap for the Introduction's niche; the background slot is left out when the reader knows
    # the problem, and a deferred hypothesis is said apart, so neither is asked for.
    assert "introduction.condition" in empty and "introduction.context" not in empty
    assert "introduction.response" in empty
    compare = next(f for f in findings if f["rule"] == "comparison-has-sources")
    assert not compare["passed"] and compare["fix_at"] == "hypothesis"
    assert coverage(findings)["failed_hard"] == 1


def test_the_join_passes_when_the_argument_fills_the_frame():
    types = ["gap", "question", "finding", "note", "conclusion", "implication", "limitation"]
    statements = {f"S{i}": _st(t) for i, t in enumerate(types)}
    placement = dict.fromkeys(statements, "results")
    findings = join_findings(GENERIC, statements, placement, cards=4)
    assert all(f["passed"] for f in findings), [f["note"] for f in findings if not f["passed"]]


class Ctx:
    """A run at the writing frame: its settings, its questions, and no outputs before it."""

    def __init__(self, answers, outputs=None):
        self.run_id = "run-1"
        self.mode = InteractionMode.light
        # The researcher answers the frame's stop here: the light policy approves no stop for them.
        self.settings = SETTINGS.model_copy(update={"light_policy_approval": False})
        self.answers = list(answers)
        self.asked = []
        self.outputs = outputs or {}

    def input(self, schema):
        """No input artifact: the run has no Writing Bank snapshot."""
        return None

    def ask(self, question, options, recommended, why, **kw):
        self.asked.append([o.id for o in options])
        if not self.answers:
            raise AskLimitReached("no more")
        option_id, params = self.answers.pop(0)
        return Answer(option_id=option_id, label="", text="", by="researcher", params=params)

    def emit(self, name, payload, summary=""):
        pass

    def upload_blocking(self, name, schema, body):
        raise RuntimeError("no Platform")

    def exists(self, step, name):
        return (step, name) in self.outputs

    def read_json(self, step, name):
        return self.outputs[(step, name)]


def test_the_researchers_choices_are_scored_again_and_taken_by_later_steps(tmp_path):
    ctx = Ctx(answers=[("built", {"edits": {"structure": "OCAR", "interval_label": "CI"}})])
    ctx.answers.append(("edited", {}))
    body, decision = frame_checkpoint(ctx, Feedback(tmp_path), "F", "Take it?", Choices())
    assert decision.approved and decision.option_id == "edited"
    assert body["chosen"] == {"structure": "OCAR", "interval_label": "CI"}
    assert body["values"]["structure"] == "OCAR"
    # Later steps take the choices from the frame, then from the join when it changed them.
    later = Ctx([], {("frame", common.WRITING_FRAME): body})
    later.settings = SimpleNamespace(**SETTINGS.model_dump())
    assert common.profile_of(later).structure == "OCAR"
    assert common.choice_values(later)["interval_label"] == "CI"
    later.outputs[("journal", common.JOIN_REPORT)] = {"chosen": {"structure": "telegraphed OCAR"}}
    assert common.profile_of(later).structure == "telegraphed OCAR"
    assert common.choice_values(later)["interval_label"] == SETTINGS.interval_label


def test_an_edit_the_frame_refuses_is_shown_on_its_scorecard(tmp_path):
    ctx = Ctx(answers=[("built", {"edits": {"structure": "LDR"}}), ("edited", {})])
    body, decision = frame_checkpoint(ctx, Feedback(tmp_path), "F", "Take it?", Choices())
    assert body["chosen"] == {} and body["values"]["structure"] == "telegraphed OCAR"
    refused = [r for r in decision.scorecard["rows"] if r["rule"] == "edit-refused"]
    assert refused and refused[0]["locator"] == "structure"


def test_the_introduction_names_where_its_moves_come_from():
    frame = writing_frame(GENERIC, resolved(GENERIC, Choices(), WritingSettings()))
    intro = next(s for s in frame["sections"] if s["section_id"] == "introduction")
    assert intro["moves_source"].startswith("Swales, Genre Analysis")
    rule = next(r for r in frame["rules"] if r["item"] == "Introduction")
    assert rule["source"].startswith("Swales, Genre Analysis")
