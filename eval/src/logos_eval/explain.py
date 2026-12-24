"""How well a run's written explanations explain, judged by Claude on a fixed scale and reported
apart from the code's score.

Code scores what code can see (``score.check_words``, ``score.loose_numbers``). Whether a text
says what the result says in words a person can act on needs a reader. The bench writes a task
for one: the scale, each text, and the results it explains (``task``). A Claude session opened on
the run's ``judge`` folder writes ``verdict.json``; that call is part of a paid run, never of a
test. The bench then reads the verdict strictly (``read``): every text and every criterion is
judged, each score is on the scale, each quote is in the text it judges. A verdict that breaks a
rule is not scored, with the reason. Where code already found words stronger than the answer and
the judge gives full marks for saying what the result says, the line says so.

The scale is fixed: its hash is in the task and must come back in the verdict."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from logos_eval import score, scores

Json = dict[str, Any]

#: each criterion: what it asks, then what earns 0, 1 and 2
SCALE: dict[str, tuple[str, str, str, str]] = {
    "says_what_the_result_says": (
        "The text gives the answer and the side the rule gave, no stronger and no weaker.",
        "It claims more (proof, cause, a side the answer does not give) or contradicts it.",
        "The answer is there but blurred, or one hypothesis is said more strongly than it is.",
        "The answer and its side are said as the rule gave them.",
    ),
    "uncertainty": (
        "The text says how sure the result is: the interval or spread, and the level it is at.",
        "No interval, spread or level, or one that is misread.",
        "One of them, or both without what they mean.",
        "The interval or spread and the level, and what they leave open.",
    ),
    "limits": (
        "The text names the limits of the result that matter for acting on it.",
        "None, or limits that are not this result's.",
        "Some, but one that changes what a person would do is left out.",
        "Those that change what a person would do.",
    ),
    "nothing_invented": (
        "Every number, source and reason in the text is in the results or the run.",
        "A number, source or cause that nothing in the results gives.",
        "Something loosely rounded or loosely attributed, not wrong.",
        "Nothing that the results do not give.",
    ),
    "for_the_person": (
        "A person who did not run the study can act on the text.",
        "Only the analyst could read it, or it says nothing to do.",
        "Readable, but the next step or what the result means for them is unclear.",
        "Plain words, what it means for them, and what to do next.",
    ),
}
SCORES = (0, 1, 2)
VERSION = hashlib.sha256(json.dumps(SCALE, sort_keys=True).encode()).hexdigest()[:16]
#: who wrote each kind of text in the Execution Workspace
BY = {"draft": "the assistant", "conclusion": "the person"}

INSTRUCTIONS = """# Judge the explanations of one run

Read `task.json`. For each text in `texts`, judge it on each criterion of `scale` with a score of
0, 1 or 2, as the criterion's anchors say. Judge only from the text and the `results` given with
it: what the rule answered (`answer`), its level, its interval and margin, and what the code
already found (`code_found`).

Write `verdict.json` in this folder:

```json
{"scale": "<the scale's version in task.json>",
 "texts": {"<text id>": {"<criterion>": {"score": 2, "quote": "<words of the text>",
                                         "why": "<one sentence>"}}}}
```

- Every text and every criterion gets a score.
- `quote` is copied exactly from the text and shows what the score rests on. A score of 0 for
  something the text leaves out has an empty quote.
- `why` is one sentence, in English.
- Do not open other files, and do not change `task.json`.
"""


def _texts(kept: score.Kept) -> dict[str, Json]:
    state = kept.of("execution").get("state") or {}
    out: dict[str, Json] = {}
    for kind, field in (("draft", "drafts"), ("conclusion", "conclusions")):
        for member, held in (state.get(field) or {}).items():
            text = held.get("text") if isinstance(held, dict) else held
            if isinstance(text, str) and text.strip():
                out[f"{kind}:{member}"] = {"kind": kind, "by": BY[kind], "member": member,
                                           "text": text}  # fmt: skip
    return out


def task(folder: Path) -> Json:
    """The task of a judge for one run, written to ``judge/`` beside it; its score is read first,
    so that the results and what code found come from the same scorer."""
    made = scores.latest(folder)
    texts = _texts(score.open_run(folder))
    keep = ("result", "part", "level", "side", "margin", "estimate", "interval", "conclusion",
            "answer")  # fmt: skip
    for text in texts.values():
        member = text["member"]
        text["results"] = [{k: r.get(k) for k in keep} for r in made["results"]
                           if r.get("member") == member]  # fmt: skip
        mine = f"{text['kind']} of {member}"
        text["code_found"] = [s["what"] for s in made["severe_found"]
                              if s["where"] == mine or s["code"] == score.PLAN]  # fmt: skip
        text["words_stronger"] = [s["what"] for s in made["severe_found"]
                                  if s["where"] == mine and s["code"] == score.WORDS]  # fmt: skip
    body = {"run": made["id"], "case": made["case"], "scale_version": VERSION,
            "scale": {k: dict(zip(("asks", "0", "1", "2"), v, strict=True))
                      for k, v in SCALE.items()},
            "texts": texts}  # fmt: skip
    to = folder / "judge"
    to.mkdir(exist_ok=True)
    (to / "task.json").write_text(json.dumps(body, ensure_ascii=False, indent=1), "utf-8")
    (to / "instructions.md").write_text(INSTRUCTIONS, encoding="utf-8")
    return body


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def problems(body: Json, verdict: Any) -> list[str]:
    """What makes a verdict unreadable; none when it can be scored."""
    if not isinstance(verdict, dict):
        return ["the verdict is not a JSON object"]
    if verdict.get("scale") != body["scale_version"]:
        return [f"the verdict is for scale {verdict.get('scale')}, not {body['scale_version']}"]
    found, judged = [], verdict.get("texts") or {}
    for text_id in sorted(set(judged) - set(body["texts"])):
        found.append(f"{text_id}: no such text")
    for text_id, text in body["texts"].items():
        given = judged.get(text_id)
        if not isinstance(given, dict):
            found.append(f"{text_id}: not judged")
            continue
        for criterion in SCALE:
            one = given.get(criterion)
            if not isinstance(one, dict):
                found.append(f"{text_id}: {criterion} not judged")
                continue
            if one.get("score") not in SCORES or isinstance(one.get("score"), bool):
                found.append(f"{text_id}: {criterion} scored {one.get('score')!r}, not 0, 1 or 2")
            quote = one.get("quote")
            if not isinstance(quote, str):
                found.append(f"{text_id}: {criterion} has no quote")
            elif quote.strip() and _plain(quote) not in _plain(text["text"]):
                found.append(f"{text_id}: {criterion} quotes words the text does not hold")
            elif not quote.strip() and one.get("score") in (1, 2):
                found.append(f"{text_id}: {criterion} gives {one['score']} with no quote")
            if len(str(one.get("why") or "")) < 10:
                found.append(f"{text_id}: {criterion} gives no reason")
        found += [f"{text_id}: {c} is not on the scale" for c in sorted(set(given) - set(SCALE))]
    return found


def read(folder: Path) -> Json:
    """The judged scores of a run, written as its ``explanation.json``, or why there are none."""
    to = folder / "judge"
    body = json.loads((to / "task.json").read_text(encoding="utf-8"))
    out: Json = {"run": body["run"], "scale_version": body["scale_version"]}
    if not body["texts"]:
        out |= score.not_scored("the run wrote no explanation")
    elif not (to / "verdict.json").is_file():
        out |= score.not_scored("no verdict was written")
    else:
        try:
            verdict = json.loads((to / "verdict.json").read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            verdict = f"not JSON: {error}"
        if wrong := problems(body, verdict):
            out |= score.not_scored("the verdict breaks its rules") | {"problems": wrong}
        else:
            out["texts"] = {}
            for text_id, text in body["texts"].items():
                given = verdict["texts"][text_id]
                scores = {c: given[c]["score"] for c in SCALE}
                line: Json = {"by": text["by"], "member": text["member"], "scores": scores,
                              "total": sum(scores.values()), "of": 2 * len(SCALE),
                              "judged": given}  # fmt: skip
                strong = text["words_stronger"]
                if strong and scores["says_what_the_result_says"] == 2:
                    line["judge_and_code_differ"] = (
                        f"code found {strong[0]}; the judge gave full marks for saying what the "
                        "result says"
                    )
                out["texts"][text_id] = line
    (folder / "explanation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return out
