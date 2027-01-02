"""One question to a model outside any conversation, answered in a shape: what code that works by
itself (the literature survey) uses, where a ``Runtime`` with its tools and turns has no part.

``web``: the model may search the open web and open pages before it answers. That is the
provider's own search tool of the Responses API; an endpoint without it raises ``NoWeb``, and the
caller goes on with what it has."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx
from openai import APIStatusError, OpenAIError
from pydantic import BaseModel, ValidationError

from .config import AgentConfig, client_of
from .framing import RULE, frame, nonce_for

#: a call that searches opens pages for minutes; one that only reads answers sooner
WEB_SECONDS, READ_SECONDS = 600.0, 240.0
TRIES = 3
#: so many calls in flight for one asker, and of them so many that search the web: the gateway
#: drops connections past that
AT_ONCE, WEB_AT_ONCE = 6, 4
SHAPE = "Answer with one JSON object and nothing else, of this JSON schema:\n{schema}"


class NoAnswer(Exception):  # noqa: N818 - a reason, not an error
    """The model gave no answer of the shape asked, with why."""


class NoWeb(NoAnswer):
    """The endpoint has no web search."""


class Unsearched(Exception):  # noqa: N818 - a reason, not an error
    """The model answered a question to the web from memory."""


@dataclass
class Spent:
    """What the calls of one asker used."""

    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    searches: int = 0


def _read[T: BaseModel](shape: type[T], text: str) -> T:
    """The answer in ``text``; one written into the schema's own frame is taken out of it."""
    try:
        return shape.model_validate_json(text)
    except ValidationError as error:
        try:
            held = json.loads(text)
        except ValueError:
            raise error from None
        inside = held.get("properties") if isinstance(held, dict) else None
        if isinstance(inside, dict) and "properties" not in shape.model_fields:
            return shape.model_validate_json(json.dumps(inside))
        raise


class Asker:
    """``booked`` is told the running totals after each call; ``over`` says the budget is spent."""

    def __init__(
        self,
        config: AgentConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
        booked: Callable[[Spent], Awaitable[None]] | None = None,
        over: Callable[[], Awaitable[bool]] | None = None,
        pause: float = 8.0,
    ) -> None:
        self.model, self.spent = config.model, Spent()
        self._api, self._client = config.api, client_of(config, http_client)
        self._booked, self._over, self._pause = booked, over, pause
        self._gate, self._web = asyncio.Semaphore(AT_ONCE), asyncio.Semaphore(WEB_AT_ONCE)

    async def __call__[T: BaseModel](
        self, prompt: str, shape: type[T], *, effort: str = "low", web: bool = False,
        outside: str = "",
    ) -> T:  # fmt: skip
        """``outside``: what the question is about in the words of papers, pages, documents and
        data; it goes framed, below a rule the model holds apart from the question."""
        rule = f"{RULE}\n\n{SHAPE.format(schema=json.dumps(shape.model_json_schema()))}"
        asked = "\n\n".join(x for x in (prompt, frame(outside, nonce_for(None, ""))) if x)
        why = again = ""
        for tried in range(TRIES):
            if tried:
                await asyncio.sleep(self._pause * tried)
            try:
                async with self._web if web else self._gate:
                    # here and not before the wait: the calls in front may have spent it
                    if self._over is not None and await self._over():
                        raise NoAnswer("the project's budget is spent")
                    async with asyncio.timeout(WEB_SECONDS if web else READ_SECONDS):
                        said = f"{rule}\n\n{again}" if again else rule
                        text = await (self._respond(said, asked, effort, web)
                                      if web or self._api == "responses"
                                      else self._chat(said, asked, effort))  # fmt: skip
                return _read(shape, text[text.find("{") : text.rfind("}") + 1])
            except APIStatusError as error:
                if web and error.status_code in (400, 404, 405, 501):
                    raise NoWeb(f"no web search here (HTTP {error.status_code})") from error
                why = f"HTTP {error.status_code}"
            except ValidationError as error:
                # the names in it are the schema's, never one the answer made up
                named = set(re.findall(r"\w+", rule))

                def at(loc: tuple[int | str, ...], named: set[str] = named) -> str:
                    return ".".join(
                        str(x) if isinstance(x, int) or x in named else "?" for x in loc
                    )

                wrong = "; ".join(
                    f"{at(e['loc']) or 'the whole'}: {e['type']}"
                    for e in error.errors(include_input=False)[:5]
                )
                why = f"an answer out of shape ({wrong})"
                again = (
                    f"Your last answer did not fit the schema: {wrong}. Answer again with the "
                    "values themselves, not the schema."
                )
            except Unsearched:
                why = "it answered without searching"
            except (OpenAIError, httpx.HTTPError, TimeoutError) as error:
                why = type(error).__name__
                if web and isinstance(error, TimeoutError):
                    break  # minutes were spent: the caller goes on with what it has
        raise NoAnswer(why)

    async def _respond(self, rule: str, prompt: str, effort: str, web: bool) -> str:
        text, searches, usage = "", 0, None
        stream = await self._client.responses.create(
            model=self.model, instructions=rule, stream=True,
            input=[{"role": "user", "content": prompt}],
            reasoning={"effort": effort}, store=False,
            **({"tools": [{"type": "web_search"}]} if web else {}),
        )  # type: ignore[call-overload]  # fmt: skip
        try:
            async for event in stream:
                if event.type == "response.output_text.delta":
                    text += event.delta
                elif event.type == "response.output_item.done":
                    # a page opened or a call that failed is no search
                    done = event.item.type == "web_search_call" and event.item.status != "failed"
                    kind = getattr(getattr(event.item, "action", None), "type", "search")
                    searches += done and kind == "search"
                elif event.type == "response.completed":
                    usage = event.response.usage
        finally:
            await stream.close()
            await self._book(
                getattr(usage, "input_tokens", 0), getattr(usage, "output_tokens", 0), searches
            )
        if web and not searches:
            raise Unsearched
        return text

    async def _chat(self, rule: str, prompt: str, effort: str) -> str:
        made = await self._client.chat.completions.create(
            model=self.model, reasoning_effort=effort,
            messages=[{"role": "system", "content": rule}, {"role": "user", "content": prompt}],
        )  # type: ignore[call-overload]  # fmt: skip
        usage: Any = made.usage
        await self._book(
            getattr(usage, "prompt_tokens", 0), getattr(usage, "completion_tokens", 0), 0
        )
        return made.choices[0].message.content or ""

    async def _book(self, read: int, wrote: int, searches: int) -> None:
        self.spent.requests += 1
        self.spent.input_tokens += read or 0
        self.spent.output_tokens += wrote or 0
        self.spent.searches += searches
        if self._booked is not None:
            await self._booked(self.spent)
