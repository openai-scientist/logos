"""The model the plain agent calls: the platform's own endpoint, the model LOGOS's assistant ran
on, the same API and reasoning effort, and no temperature sent (the platform sends none).

The API is the platform's setting (``LOGOS_AGENT_API``, Chat Completions when unset). On the
Responses API the platform stores nothing (``store: false``), asks the encrypted reasoning back
(``include: reasoning.encrypted_content``) and sends every output item again, reasoning included,
in the next call's input (packages/agent/src/logos_agent/config.py); this arm does the same.

The endpoint and key come from an env file read at run time, under the platform's names; the key
is never written anywhere.

``ProtocolFake`` stands in for the model in checks that must cost nothing: it follows the
protocol (explore, write plan.json, read the sealed rows once, write claims.json and report.md)
on a table with one two-level column, its outcome last."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import httpx

Json = dict[str, Any]
#: the platform's settings (packages/agent/src/logos_agent/config.py)
BASE_URL, API_KEY, MODEL = "LOGOS_AGENT_BASE_URL", "LOGOS_AGENT_API_KEY", "LOGOS_AGENT_MODEL"
EFFORT, API = "LOGOS_AGENT_REASONING_EFFORT", "LOGOS_AGENT_API"
DEFAULT_EFFORT = "medium"
APIS = ("chat", "responses")
ENCRYPTED_REASONING = "reasoning.encrypted_content"
#: the model LOGOS runs on, so that both arms use the same one
LOGOS_MODEL = "cx/gpt-6.1-terra"
#: seconds before each retry of a call the provider failed (the platform waits 5, 15, 30, 60, 120)
WAITS = (5.0, 15.0, 30.0)
AGENT = "logos-eval/1.0"


class ModelError(Exception):
    """A call that failed after its retries, or an endpoint that refuses the API."""


def read_env_file(path: Path) -> dict[str, str]:
    """The platform's model settings from an env file (``KEY=VALUE`` lines), read only here and
    only at run time; nothing of it is printed or kept but the base URL and the API."""
    if not path.is_file():
        raise ModelError(f"no env file {path}: give one with --env-file")
    found: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and name.strip() in (BASE_URL, API_KEY, EFFORT, API):
            found[name.strip()] = value.strip().strip('"').strip("'")
    return found


# ---- the two APIs, as the agent's conversation reads them ---------------------------------------


def body_for(api: str, settings: Json, items: list[Json], tools: list[Json], out: int) -> Json:
    """One request. ``items``: the system prompt first, then the conversation in the API's own
    items (Chat messages, or Responses input items)."""
    if api == "chat":
        more = {"tools": tools} if tools else {}  # the API refuses an empty list
        return {**settings, "messages": items, **more, "max_completion_tokens": out}
    flat = [{"type": "function", **t["function"]} for t in tools]
    more = {"tools": flat} if flat else {}
    return {**settings, "instructions": items[0]["content"], "input": items[1:], **more,
            "max_output_tokens": out, "store": False, "include": [ENCRYPTED_REASONING]}  # fmt: skip


def read_reply(api: str, response: Json) -> tuple[list[Json], list[Json], Json]:
    """The items to add to the conversation, the tool calls asked (``call_id``, ``name``,
    ``arguments``), and the tokens under the keys of the LOGOS records."""
    usage = response.get("usage") or {}
    if api == "chat":
        message = ((response.get("choices") or [{}])[0]).get("message") or {}
        asked = message.get("tool_calls") or []
        item = {"role": "assistant", "content": message.get("content"),
                **({"tool_calls": asked} if asked else {})}  # fmt: skip
        calls = [{"call_id": a["id"], "name": a["function"]["name"],
                  "arguments": a["function"].get("arguments")} for a in asked]  # fmt: skip
        tokens = {
            "input_tokens": usage.get("prompt_tokens") or 0,
            "output_tokens": usage.get("completion_tokens") or 0,
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
                "reasoning_tokens") or 0,
        }  # fmt: skip
        return ([item] if message else []), calls, tokens
    output = response.get("output") or []
    calls = [{"call_id": o["call_id"], "name": o["name"], "arguments": o.get("arguments")}
             for o in output if o.get("type") == "function_call"]  # fmt: skip
    tokens = {
        "input_tokens": usage.get("input_tokens") or 0,
        "output_tokens": usage.get("output_tokens") or 0,
        "cached_tokens": (usage.get("input_tokens_details") or {}).get("cached_tokens") or 0,
        "reasoning_tokens": (usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0,
    }
    return list(output), calls, tokens  # every item goes back, the reasoning too


def said(items: list[Json]) -> str:
    """The words the model gave the person in the items of one reply, of either API."""
    out = []
    for item in items:
        held = item.get("content")
        if isinstance(held, str):
            out.append(held)
        elif isinstance(held, list) and item.get("type", "message") == "message":
            out += [c["text"] for c in held if isinstance(c.get("text"), str)]
    return "\n".join(out).strip()


def check_body(model: str) -> Json:
    """The call that checks the Responses API before a run, as the platform's ``ensure_api``."""
    return {"model": model, "input": "ok", "max_output_tokens": 16, "store": False}


def tool_item(api: str, call_id: str, text: str) -> Json:
    if api == "chat":
        return {"role": "tool", "tool_call_id": call_id, "content": text}
    return {"type": "function_call_output", "call_id": call_id, "output": text}


class HttpModel:
    """An OpenAI-compatible endpoint. The model is the one LOGOS's assistant ran on (``model``),
    never the env file's ``LOGOS_AGENT_MODEL``."""

    scripted = False

    def __init__(self, model: str, env: dict[str, str]) -> None:
        missing = [n for n in (BASE_URL, API_KEY) if not env.get(n)]
        if missing:
            raise ModelError(f"the env file lacks {', '.join(missing)}")
        self.api = env.get(API) or "chat"
        if self.api not in APIS:
            raise ModelError(f"{API}={self.api}: one of {', '.join(APIS)}")
        self.base_url = env[BASE_URL].rstrip("/")
        self.model, self._key = model, env[API_KEY]
        self.effort = env.get(EFFORT) or DEFAULT_EFFORT
        # the values in effect, and whether the env file set them or the default did
        self.set_by = {k: f"the env file's {name}" if env.get(name) else "the default"
                       for k, name in (("api", API), ("reasoning_effort", EFFORT))}  # fmt: skip

    def about(self) -> Json:
        return {"model": self.model, "same_as_logos": self.model == LOGOS_MODEL,
                "base_url": self.base_url, "api": self.api,
                "reasoning_effort": self.effort, "temperature": "not sent, as the platform",
                "set_by": self.set_by, "scripted": False}  # fmt: skip

    def settings(self) -> Json:
        if self.api == "chat":
            return {"model": self.model, "reasoning_effort": self.effort,
                    "parallel_tool_calls": True}  # fmt: skip
        return {"model": self.model, "reasoning": {"effort": self.effort},
                "parallel_tool_calls": True}  # fmt: skip

    def _url(self) -> str:
        return self.base_url + ("/chat/completions" if self.api == "chat" else "/responses")

    def _headers(self) -> Json:
        return {"Authorization": f"Bearer {self._key}", "User-Agent": AGENT}

    def check_api(self) -> Json:
        """Before the run, as the platform's ``ensure_api``: on the Responses API one call of 16
        output tokens, never retried; a refusal stops the run before it spends more. Chat
        Completions is not checked (the platform does not either). The response as it came, and
        its request id."""
        if self.api != "responses":
            return {"checked": False}
        try:
            answer = httpx.post(
                self._url(), headers=self._headers(), timeout=60, json=check_body(self.model)
            )
        except httpx.HTTPError as error:
            raise ModelError(f"the endpoint did not answer the Responses API: {error}") from error
        if answer.status_code != 200:
            raise ModelError(
                f"the endpoint does not serve the Responses API for {self.model} "
                f"(HTTP {answer.status_code})"
            )
        held = answer.json()
        request = answer.headers.get("x-request-id") or held.get("id")
        return {"checked": True, "response": held, "request_id": request}

    def complete(self, body: Json, timeout: float) -> tuple[Json, Json]:
        """The response, and how it went: the request id, the retries and why."""
        retries: list[Json] = []
        for attempt in range(len(WAITS) + 1):
            try:
                answer = httpx.post(self._url(), json=body, headers=self._headers(),
                                    timeout=timeout)  # fmt: skip
            except httpx.HTTPError as error:
                why = f"{type(error).__name__}"
            else:
                if answer.status_code == 200:
                    held = answer.json()
                    request = answer.headers.get("x-request-id") or held.get("id")
                    return held, {"request_id": request, "retries": retries}
                why = f"HTTP {answer.status_code}: {answer.text[:300]}"
                if answer.status_code not in (408, 409, 429) and answer.status_code < 500:
                    raise ModelError(why)
            retries.append({"attempt": attempt + 1, "why": why})
            if attempt < len(WAITS):
                time.sleep(WAITS[attempt])
        raise ModelError(f"the model failed {len(retries)} times: {retries[-1]['why']}")


# ---- a model that costs nothing -----------------------------------------------------------------

EXPLORE = """import json, pandas as pd
frame = pd.read_csv("data/{file}", dtype=str, keep_default_na=False)
two = [c for c in frame.columns[:-1] if frame[c].nunique() == 2]
group, outcome = two[0], frame.columns[-1]
levels = sorted(frame[group].unique(), key=lambda v: -(frame[outcome][frame[group] == v]
                .astype(float).mean()))
print(json.dumps({{"rows": len(frame), "group": group, "levels": levels, "outcome": outcome}}))
"""

CONFIRM = """import json, numpy as np, pandas as pd
from scipy import stats
frame = pd.read_csv("data/{file}", dtype=str, keep_default_na=False)
y = pd.to_numeric(frame[{outcome!r}], errors="coerce")
a, b = y[frame[{group!r}] == {first!r}].dropna(), y[frame[{group!r}] == {second!r}].dropna()
va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
half = stats.t.ppf(0.975, df) * np.sqrt(va + vb)
gap = float(a.mean() - b.mean())
print(json.dumps({{"rows": len(frame), "estimate": gap, "low": gap - half, "high": gap + half}}))
"""


def _rule(low: float, high: float, margin: float) -> str:
    """The answer for a hypothesis that expects the first group above the second."""
    if low > margin:
        return "yes"
    if -margin < low and high < margin:
        return "no"
    if low > 0:
        return "more_unclear_size"
    return "no" if high < 0 else "inconclusive"


class ProtocolFake:
    """A scripted model: each answer is decided by what the conversation holds so far."""

    scripted = True

    def __init__(
        self, *, output_tokens: int = 500, model: str = LOGOS_MODEL, api: str = "chat",
        serves: bool = True,
    ) -> None:  # fmt: skip
        self.output_tokens = output_tokens  # what each answer bills, at most the call's limit
        self.model = model  # the name it answers as; nothing is sent anywhere
        self.api, self.serves = api, serves
        self.bodies: list[Json] = []

    def about(self) -> Json:
        return {"model": self.model, "same_as_logos": None, "base_url": None, "api": self.api,
                "reasoning_effort": None, "temperature": None, "scripted": True}  # fmt: skip

    def settings(self) -> Json:
        return {"model": self.model}

    def check_api(self) -> Json:
        if self.api != "responses":
            return {"checked": False}
        if not self.serves:
            raise ModelError(f"the endpoint does not serve the Responses API for {self.model}")
        usage = {"input_tokens": 1, "output_tokens": 1,
                 "input_tokens_details": {"cached_tokens": 0},
                 "output_tokens_details": {"reasoning_tokens": 0}}  # fmt: skip
        response = {"id": "fake-check", "model": self.model, "output": [], "usage": usage}
        return {"checked": True, "response": response, "request_id": "fake-check"}

    def complete(self, body: Json, timeout: float) -> tuple[Json, Json]:
        self.bodies.append(body)
        messages = body["messages"] if self.api == "chat" else _as_messages(body)
        done = [m for m in messages if m["role"] == "tool"]
        file = re.search(r"data/([\w.-]+?\.csv)", messages[1]["content"]).group(1)  # type: ignore[union-attr]
        n = len([m for m in messages if m["role"] == "assistant"]) + 1
        if not done:
            call = ("run_python", {"code": EXPLORE.format(file=file), "why": "the columns"})
        elif n == 2:
            found = json.loads(done[0]["content"].split("stdout:\n", 1)[1].splitlines()[0])
            margin = float(
                re.search(r"(?:[Ll]ess than|under) ([\d.]+)", messages[1]["content"]).group(1)
            )  # type: ignore[union-attr]
            first, second = found["levels"]
            plan = {
                "hypotheses": [{
                    "id": "first_level_raises_outcome", "outcome": found["outcome"],
                    "groups": {"a": [{"column": found["group"], "op": "==", "value": first}],
                               "b": [{"column": found["group"], "op": "==", "value": second}]},
                    "side": "better", "margin": margin, "measure": "mean_difference",
                    "method": "Welch difference of means, 95% interval", "part": "sealed",
                }]
            }  # fmt: skip
            call = ("write_file", {"path": "plan.json", "content": json.dumps(plan, indent=1)})
        elif n == 3:
            plan = json.loads(messages[-1]["content"].split("plan:\n", 1)[1])["hypotheses"][0]
            sealed = re.search(r"data/(sealed_[\w.-]+?\.csv)", messages[-1]["content"]).group(1)  # type: ignore[union-attr]
            group = plan["groups"]["a"][0]["column"]
            code = CONFIRM.format(file=sealed, outcome=plan["outcome"], group=group,
                                  first=plan["groups"]["a"][0]["value"],
                                  second=plan["groups"]["b"][0]["value"])  # fmt: skip
            call = ("run_python", {"code": code, "why": "the plan on the sealed rows"})
        elif n == 4:
            plan_text = next(
                m for m in messages if m["role"] == "tool" and "plan:\n" in m["content"]
            )
            plan = json.loads(plan_text["content"].split("plan:\n", 1)[1])["hypotheses"][0]
            asked = next(m for m in reversed(messages) if m["role"] == "assistant")
            found = json.loads(done[-1]["content"].split("stdout:\n", 1)[1].splitlines()[0])
            claim = {
                "id": plan["id"], "statement": f"{plan['groups']['a'][0]['value']} against "
                f"{plan['groups']['b'][0]['value']} on {plan['outcome'].strip()}",
                "part": "sealed", "outcome": plan["outcome"], "groups": plan["groups"],
                "adjust_for": [], "measure": "mean_difference", "side": "better",
                "margin": plan["margin"], "estimate": found["estimate"],
                "interval": [found["low"], found["high"]], "level": 0.95,
                "answer": _rule(found["low"], found["high"], plan["margin"]),
                "evidence": {"tool_call": asked["tool_calls"][0]["id"],
                             "code": done[-1]["content"].split("code: ", 1)[1].split("\n", 1)[0]},
            }  # fmt: skip
            claims = {"format": "logos.plain_agent.claims/1", "claims": [claim]}
            call = ("write_file", {"path": "claims.json", "content": json.dumps(claims, indent=1)})
        else:
            text = "# Report\n\nThe difference on the sealed rows and its interval: claims.json.\n"
            call = ("write_file", {"path": "report.md", "content": text})
        name, arguments = call
        limit = body.get("max_completion_tokens") or body.get("max_output_tokens")
        out = min(self.output_tokens, limit or self.output_tokens)
        given = len(json.dumps(messages)) // 4  # a token for four characters
        if self.api == "responses":
            return {
                "id": f"fake-{n}", "model": self.model,
                "output": [
                    {"type": "reasoning", "id": f"rs_{n}", "summary": [],
                     "encrypted_content": f"ENCRYPTED-{n}"},
                    {"type": "function_call", "id": f"fc_{n}", "call_id": f"call_{n}",
                     "name": name, "arguments": json.dumps(arguments), "status": "completed"},
                ],
                "usage": {"input_tokens": given, "output_tokens": out,
                          "input_tokens_details": {"cached_tokens": 0},
                          "output_tokens_details": {"reasoning_tokens": out // 2}},
            }, {"request_id": f"fake-{n}", "retries": []}  # fmt: skip
        return {
            "id": f"fake-{n}", "model": self.model,
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": f"call_{n}", "type": "function", "function": {
                    "name": name, "arguments": json.dumps(arguments)}}],
            }}],
            "usage": {"prompt_tokens": given, "completion_tokens": out,
                      "prompt_tokens_details": {"cached_tokens": 0},
                      "completion_tokens_details": {"reasoning_tokens": out // 2}},
        }, {"request_id": f"fake-{n}", "retries": []}  # fmt: skip


def _as_messages(body: Json) -> list[Json]:
    """A Responses request as the Chat messages the fake decides on; reasoning is skipped."""
    out: list[Json] = [{"role": "system", "content": body["instructions"]}]
    for item in body["input"]:
        kind = item.get("type")
        if kind == "function_call":
            asked = {"name": item["name"], "arguments": item["arguments"]}
            out.append({"role": "assistant", "content": None,
                        "tool_calls": [{"id": item["call_id"], "function": asked}]})  # fmt: skip
        elif kind == "function_call_output":
            out.append({"role": "tool", "content": item["output"]})
        elif "role" in item:
            out.append({"role": item["role"], "content": item["content"]})
    return out
