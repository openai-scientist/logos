"""The question to the researcher about who the question is about, and what is stored from the
answer. The tool ``ask_population`` asks it from the agent loop and the prelude asks it before any
map exists; both put the same question and store the same answer."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import Presence
from logos_engine.answering import under_answer
from logos_engine.context import AskOption, RunContext
from logos_engine.harness import Actor
from logos_engine.harness.checkpoint import frame
from logos_engine.harness.permissions import policy_for

from logos_dataset import framing, population
from logos_dataset.checkpoints import CHECKPOINTS, HEADERS
from logos_dataset.workspace import question_rows

#: The name of the action the researcher is asked about.
ACTION = "dataset.ask_population"
HEADER = HEADERS[ACTION]

#: The static sentences of the question, by id: English and Vietnamese, with ``{slots}``.
_SAY: dict[str, tuple[str, str]] = {
    "why": (
        "The result speaks for the people you choose. The run never waits for the answer: "
        "without one it takes the first option and says that you did not confirm it.",
        "Kết quả nói thay cho những người bạn chọn. Lượt chạy không chờ câu trả lời: nếu không "
        "có, nó lấy lựa chọn đầu tiên và ghi rằng bạn chưa xác nhận.",
    ),
    "about_them": (
        "The result speaks only for the rows with this label; every row stays in the table.",
        "Kết quả chỉ nói thay cho các dòng có nhãn này; mọi dòng vẫn ở trong bảng.",
    ),
    "about_all": (
        "No limit on who the result speaks for is recorded.",
        "Không ghi giới hạn nào về việc kết quả nói thay cho ai.",
    ),
    "facts": (
        "{question} Your question: {asked} Each option is a label of a column of one answer per "
        "row that shares a word with it. The table keeps every row whatever you choose.",
        "{question} Câu hỏi của bạn: {asked} Mỗi lựa chọn là một nhãn của một cột có một câu trả "
        "lời cho mỗi dòng và có chung một từ với câu hỏi. Bảng giữ mọi dòng dù bạn chọn gì.",
    ),
    "suggested": (
        "{label}: of the labels that share a word with your question, it holds the most rows. "
        "{approves} Choose {everyone} when your question is about every row: then no limit on "
        "who the result speaks for is recorded.",
        "{label}: trong các nhãn có chung một từ với câu hỏi của bạn, nó có nhiều dòng nhất. "
        "{approves} Chọn {everyone} khi câu hỏi của bạn nói về mọi dòng: khi đó không ghi giới "
        "hạn nào về việc kết quả nói thay cho ai.",
    ),
    "risk": ("Risk", "Rủi ro"),
}


def say(key: str, language: str = "en", **slots: object) -> str:
    """The sentence ``key`` in ``language`` (``vi``, else English) with ``slots``."""
    english, vietnamese = _SAY[key]
    return (vietnamese if language == "vi" else english).format(**slots)


WHY = say("why")
ABOUT_THEM = say("about_them")
ABOUT_ALL = say("about_all")


def _text(ws: Any, first: dict[str, Any], language: str = "en") -> str:
    """The question as the frame of a choice among options: the suggestion names the option code
    recommends and why, not an approval."""
    checkpoint = CHECKPOINTS[ACTION].in_language(language)
    asked = population.question_of(ws)
    text = frame(
        checkpoint.decides,
        say("facts", language, question=population.QUESTION, asked=asked),
        say(
            "suggested",
            language,
            label=first["label"],
            approves=checkpoint.if_approved,
            everyone=population.EVERYONE_LABEL,
        ),
        checkpoint.otherwise,
        checkpoint.why,
    )
    return f"{text}\n{say('risk', language)}: {checkpoint.risk}"


def options_of(offered: list[dict[str, Any]], language: str = "en") -> list[AskOption]:
    return [
        *(
            AskOption(id=o["id"], label=o["label"], description=say("about_them", language))
            for o in offered
        ),
        AskOption(
            id=population.EVERYONE,
            label=population.EVERYONE_LABEL,
            description=say("about_all", language),
        ),
    ]


def ask_args(ws: Any, offered: list[dict[str, Any]], language: str = "en") -> tuple[Any, ...]:
    """What ``ask`` and ``ask_async`` take for the question, in order."""
    first = offered[0]
    return (
        _text(ws, first, language),
        framing.recommended_first(options_of(offered, language), first["id"]),
        first["id"],
        say("why", language),
    )


def chosen(
    ctx: RunContext, ws: Any, offered: list[dict[str, Any]], answer: Any | None
) -> dict[str, Any]:
    """The answer to store for ``offered``: the researcher's pick, or the first option by code when
    there is none (``answer`` None: the researcher is away). ``early`` marks an answer given before
    the map, which the map keeps while its choice is still offered."""
    options = options_of(offered)
    pick, by = offered[0]["id"], "code"
    if answer is None:
        ctx.assume(
            population.QUESTION,
            [o.label for o in options],
            options[0].label,
            "the researcher is away",
        )
    elif answer.by == "researcher" and answer.option_id in {o.id for o in options}:
        pick, by = answer.option_id, "researcher"
    elif answer.by == "researcher":  # a typed answer names no column: the first stands
        ctx.assume(
            population.QUESTION,
            [o.label for o in options],
            options[0].label,
            "the answer named none of the options",
        )
    picked = next((o for o in offered if o["id"] == pick), None)
    return {
        "offered": population.key_of(offered),
        "column": picked["column"] if picked else None,
        "levels": picked["levels"] if picked else None,
        "by": by,
        "early": not question_rows(ws),
        # the researcher's answer this record stands on, for each later write of it
        **({"answer_ref": answer.ref("population")} if by == "researcher" else {}),
    }


def ask_before_the_map(ctx: RunContext, ws: Any, offered: list[dict[str, Any]]) -> None:
    """Put the question to the researcher from a worker thread, before any map exists, and store the
    answer: the map takes it when it is stored. A run that stops while the question is open asks
    it again and gets the stored answer, never a second gate. A researcher who is away is not
    asked: the first option stands, by code."""
    away = policy_for(ctx.request).presence is Presence.away
    answer = (
        None
        if away
        else ctx.ask(
            *ask_args(ws, offered, ctx.language),
            counted=False,
            header=CHECKPOINTS[ACTION].in_language(ctx.language).header,
            action=ACTION,
        )
    )
    record = chosen(ctx, ws, offered, answer)
    theirs = record["by"] == "researcher"
    with under_answer(record.get("answer_ref", "")):  # the records the write makes cite it
        ws.put(
            population.ANSWER,
            record,
            Actor.user if theirs else Actor.code,
            **({"answer_ref": record["answer_ref"]} if theirs else {}),
        )
