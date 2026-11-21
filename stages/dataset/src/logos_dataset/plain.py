"""A question in plain words: a model rewrites the question and the options of a gate for a
beginner, and code keeps the rewrite only when it says the same thing. The numbers, the column
names and the option ids of the words code wrote stay as they were, the lengths hold and the frame
is intact; otherwise the researcher sees the words of code. The model sees the question and its
options, never a data row."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from logos_contract.language import DEFAULT_LANGUAGE
from logos_engine import Finish, RunContext
from logos_engine.context import AskOption
from logos_engine.harness.calls import CallSpec, call
from logos_engine.harness.tool_rules import ToolRule, violations
from logos_engine.i18n import bind_sentence
from pydantic import BaseModel

from logos_dataset import framing
from logos_dataset.ask import REPAIRS, SUBMIT, prompt_json, repair_problems
from logos_dataset.prompts import load, render

MAX_QUESTION = 600  # characters of the rewritten question
MAX_LABEL_WORDS = 5
MAX_DESCRIPTION = 160
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
#: A name of a column as code writes it: an inner capital or an underscore ("RemoteWork").
_NAME = re.compile(r"\b(?=\w*(?:_|[a-z][A-Z]))\w{3,}\b")
#: The sentence that makes approving an import the researcher's statement about the dataset's
#: terms. The import sends that statement as theirs, so no rewrite may drop or soften it.
CONFIRMS_TERMS = (
    "Approving records that you read these terms and that they allow the Platform to keep a copy "
    "of the file."
)
#: Sentences a rewrite keeps word for word: what approving means is in their exact words.
VERBATIM = (CONFIRMS_TERMS,)
# the same statement, word for word, when the researcher reads Vietnamese
bind_sentence(
    "vi",
    CONFIRMS_TERMS,
    "Khi chọn Đồng ý, bạn xác nhận rằng mình đã đọc các điều khoản này và chúng cho phép Platform "
    "giữ một bản sao của tệp.",
)


class PlainAnswer(BaseModel):
    question: str
    options: list[dict[str, Any]]


def _numbers(text: str) -> Counter[str]:
    return Counter(n.rstrip(".,") for n in _NUMBER.findall(text))


def _words(question: str, options: list[AskOption]) -> str:
    return " ".join([question, *(f"{o.label} {o.description}" for o in options)])


@dataclass(frozen=True)
class Rewrite:
    """What the rules check: the question and options code wrote, the topic label, and the rewrite
    a model sent."""

    question: str
    options: list[AskOption]
    header: str
    said: Any

    def new_question(self) -> str | None:
        found = self.said.get("question") if isinstance(self.said, dict) else None
        return found if isinstance(found, str) else None

    def new_options(self) -> list[dict[str, Any]] | None:
        given = self.said.get("options") if isinstance(self.said, dict) else None
        if not isinstance(given, list) or not all(isinstance(i, dict) for i in given):
            return None
        if any(
            not isinstance(i.get("label"), str) or not isinstance(i.get("description"), str)
            for i in given
        ):
            return None
        return given


def _shape(r: Rewrite) -> str | None:
    if r.new_question() is None or r.new_options() is None:
        return "send question as text and options as a list, each with a label and a description"
    return None


def _ids(r: Rewrite) -> str | None:
    new = r.new_options()
    if new is None or [i.get("id") for i in new] == [o.id for o in r.options]:
        return None
    return f"options must keep the ids {[o.id for o in r.options]} in this order"


def _question_form(r: Rewrite) -> str | None:
    text = r.new_question()
    if text is None or (len(text) <= MAX_QUESTION and text.strip().endswith("?")):
        return None
    return f"the question is at most {MAX_QUESTION} characters and ends with a '?'"


def _question_numbers(r: Rewrite) -> str | None:
    text = r.new_question()
    if text is None or _numbers(_words(text, [])) == _numbers(r.question):
        return None
    return "the numbers of the question must be the ones of the original, no more or less"


def _option_numbers(r: Rewrite) -> str | None:
    new = r.new_options()
    if new is None:
        return None
    shown = " ".join(f"{i['label']} {i['description']}" for i in new)
    if set(_numbers(shown)) <= set(_numbers(_words(r.question, r.options))):
        return None
    return "an option holds a number that is in neither the question nor the options"


def _names(r: Rewrite) -> str | None:
    text = r.new_question()
    if text is None:
        return None
    lost = sorted(set(_NAME.findall(r.question)) - set(_NAME.findall(text)))
    return f"keep these column names in the question: {', '.join(lost)}" if lost else None


def _verbatim(r: Rewrite) -> str | None:
    text = r.new_question()
    if text is None:
        return None
    lost = [sentence for sentence in VERBATIM if sentence in r.question and sentence not in text]
    return f"keep this sentence word for word: {lost[0]}" if lost else None


def _lengths(r: Rewrite) -> str | None:
    new = r.new_options()
    if new is None:
        return None
    if any(len(i["label"].split()) > MAX_LABEL_WORDS for i in new):
        return f"a label has at most {MAX_LABEL_WORDS} words"
    if any(len(i["description"]) > MAX_DESCRIPTION for i in new):
        return f"a description has at most {MAX_DESCRIPTION} characters"
    return None


def _frame(r: Rewrite) -> str | None:
    text, new = r.new_question(), r.new_options()
    if text is None or new is None or any(not isinstance(i.get("id"), str) for i in new):
        return None
    framed = [AskOption(id=i["id"], label=i["label"], description=i["description"]) for i in new]
    found = framing.frame_problems(r.header, text, framed)
    return "; ".join(found) if found else None


#: The hard rules of the rewrite: the prompt prints them and the same list checks the answer.
RULES = (
    ToolRule(
        "Send the question as text and the options as a list, each with an id, a label and a "
        "description.",
        _shape,
        "send the answer in that shape",
    ),
    ToolRule(
        "Keep the ids of the options and their order exactly as given.",
        _ids,
        "copy the ids in the order given",
    ),
    ToolRule(
        f"The question is at most {MAX_QUESTION} characters and ends with a question mark.",
        _question_form,
        "shorten the question and end it with a question mark",
    ),
    ToolRule(
        "Keep every number of the question exactly as written; add none and drop none.",
        _question_numbers,
        "write the same numbers as the original question",
    ),
    ToolRule(
        "An option holds no number that is in neither the question nor the options.",
        _option_numbers,
        "take a number from the question or leave it out",
    ),
    ToolRule(
        "Keep every column name exactly as written, such as RemoteWork.",
        _names,
        "write the column names as the original question does",
    ),
    ToolRule(
        "Keep word for word every sentence that says what approving records.",
        _verbatim,
        "copy that sentence exactly as the original question writes it",
    ),
    ToolRule(
        f"A label has at most {MAX_LABEL_WORDS} words and a description at most "
        f"{MAX_DESCRIPTION} characters.",
        _lengths,
        "shorten the label or the description",
    ),
    ToolRule(
        'The first option is the recommended one and its label ends with " (recommended)"; no '
        "other label does, and nothing uses an ellipsis.",
        _frame,
        "mark only the first option as recommended and write every word out",
    ),
)


CALL = CallSpec(
    "plain_question",
    RULES,
    "the question and the options as code wrote them stand",
    timeout_s=10,
)


def problems(
    question: str, options: list[AskOption], header: str, said: dict[str, Any]
) -> list[str]:
    """What is wrong with the rewrite ``said`` of a question: an empty list means code keeps it.
    A rewrite that has the wrong shape is judged by that alone."""
    r = Rewrite(question, options, header, said)
    if shape := violations(RULES[:1], r):
        return [p for _, p in shape]
    return [p for _, p in violations(RULES[1:], r)]


def kept_or_original(
    question: str, options: list[AskOption], header: str, said: dict[str, Any] | None
) -> tuple[str, list[AskOption]]:
    """The rewrite when ``problems`` finds none; the words of code otherwise."""
    if said is None or problems(question, options, header, said):
        return question, options
    return said["question"].strip(), [
        AskOption(id=i["id"], label=i["label"].strip(), description=i["description"].strip())
        for i in said["options"]
    ]


async def reword(
    ctx: RunContext, question: str, options: list[AskOption], header: str
) -> tuple[str, list[AskOption]]:
    """The question and the options in plain words for a beginner, or as they were when the
    setting is off, no model answers or the rewrite changes what is said."""
    if not getattr(ctx.settings, "plain_questions", False):
        return question, options
    if ctx.language != DEFAULT_LANGUAGE:  # the gate puts it in the researcher's language
        return question, options
    template = load("plain")

    def validate(args: dict[str, Any], trace: Any) -> tuple[PlainAnswer | None, list[str]]:
        found = problems(question, options, header, args)
        if found:
            return None, repair_problems(template["repair"], found)
        return PlainAnswer(question=args["question"], options=args["options"]), []

    task = render(
        template["user"],
        header=header,
        question=question,
        options=prompt_json([o.model_dump() for o in options]),
    )
    result = await call(
        ctx,
        CALL,
        role="stage",
        system=template["system"],
        task=task,
        finish=Finish(PlainAnswer, lambda output, trace: [], validate=validate),
        repairs=REPAIRS,
        finish_name=SUBMIT,
    )
    if result is None:  # no model answered: the words of code stand
        return question, options
    output = result.output
    said = None if output is None else {"question": output.question, "options": output.options}
    return kept_or_original(question, options, header, said)
