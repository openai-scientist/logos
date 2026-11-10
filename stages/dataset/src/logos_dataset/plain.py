"""A question in plain words: a model rewrites the question and the options of a gate for a
beginner, and code keeps the rewrite only when it says the same thing. The numbers, the column
names and the option ids of the words code wrote stay as they were, the lengths hold and the frame
is intact; otherwise the researcher sees the words of code. The model sees the question and its
options, never a data row."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from logos_engine import Finish, RunContext, run_call
from logos_engine.context import AskOption
from logos_engine.framing import RULE
from logos_engine.provider import ProviderError, ServiceUnavailable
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


class PlainAnswer(BaseModel):
    question: str
    options: list[dict[str, Any]]


def _numbers(text: str) -> Counter[str]:
    return Counter(n.rstrip(".,") for n in _NUMBER.findall(text))


def _words(question: str, options: list[AskOption]) -> str:
    return " ".join([question, *(f"{o.label} {o.description}" for o in options)])


def problems(
    question: str, options: list[AskOption], header: str, said: dict[str, Any]
) -> list[str]:
    """What is wrong with the rewrite ``said`` of a question: an empty list means code keeps it."""
    new_question = said.get("question")
    given = said.get("options")
    if not isinstance(new_question, str) or not isinstance(given, list):
        return ["send question as text and options as a list"]
    new = [item for item in given if isinstance(item, dict)]
    if [i.get("id") for i in new] != [o.id for o in options]:
        return [f"options must keep the ids {[o.id for o in options]} in this order"]
    if any(
        not isinstance(i.get("label"), str) or not isinstance(i.get("description"), str)
        for i in new
    ):
        return ["every option needs a label and a description as text"]
    errors: list[str] = []
    if len(new_question) > MAX_QUESTION or not new_question.strip().endswith("?"):
        errors.append(f"the question is at most {MAX_QUESTION} characters and ends with a '?'")
    if _numbers(_words(new_question, [])) != _numbers(question):
        errors.append(
            "the numbers of the question must be the ones of the original, no more or less"
        )
    shown = " ".join(f"{i['label']} {i['description']}" for i in new)
    if not set(_numbers(shown)) <= set(_numbers(_words(question, options))):
        errors.append("an option holds a number that is in neither the question nor the options")
    lost = sorted(set(_NAME.findall(question)) - set(_NAME.findall(new_question)))
    if lost:
        errors.append(f"keep these column names in the question: {', '.join(lost)}")
    if any(len(i["label"].split()) > MAX_LABEL_WORDS for i in new):
        errors.append(f"a label has at most {MAX_LABEL_WORDS} words")
    if any(len(i["description"]) > MAX_DESCRIPTION for i in new):
        errors.append(f"a description has at most {MAX_DESCRIPTION} characters")
    framed = [AskOption(id=i["id"], label=i["label"], description=i["description"]) for i in new]
    errors += framing.frame_problems(header, new_question, framed)
    return errors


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
    try:
        result = await run_call(
            ctx,
            "plain_question",
            role="stage",
            system=f"{template['system']}\n\n{RULE}",
            task=task,
            finish=Finish(PlainAnswer, lambda output, trace: [], validate=validate),
            repairs=REPAIRS,
            finish_name=SUBMIT,
        )
    except (ProviderError, ServiceUnavailable):  # no model answered: the words of code stand
        return question, options
    output = result.output
    said = None if output is None else {"question": output.question, "options": output.options}
    return kept_or_original(question, options, header, said)
