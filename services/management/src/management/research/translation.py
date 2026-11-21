"""What a stage wrote in English, read in the language the run's project is read in.

The agents of a Vietnamese run write to the researcher in Vietnamese; the documents code writes
(a finding, a report) are English. When such a document is downloaded, each paragraph is put in
Vietnamese by one call to the run's stage model, and code keeps a paragraph's translation only when
it holds every number, every name in backticks and every column-like name of the English, as many
times as the English does (S1). Any other paragraph stays as it was written. A table, a fenced
block and a paragraph with no words are never sent.

Translations are kept per run (``TextTranslation``): the next download costs nothing, and the
tokens count in the run's budget and in the cost ledger. A run with no tokens left is served the
English. The original bytes stay what they were; a client asks for them by name.
"""

import hashlib
import json
import logging
import re
from collections import Counter
from datetime import UTC, datetime
from uuid import uuid4

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.research.admission import run_settings
from management.research.cost_ledger import Part, record_translation_usage
from management.research.model_gateway import provider_client, response_usage
from management.research.model_profiles import role_config
from management.research.models import ResearchRun, TextTranslation
from management.research.stage_runs import recompute_run_tokens

logger = logging.getLogger(__name__)

LANGUAGES = {"vi": "Vietnamese"}
#: The most characters sent in one call; a longer document goes in several.
CALL_CHARS = 6000

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_CODE = re.compile(r"`[^`\n]+`")
#: A name as code or a table writes it: an underscore or an inner capital ("RemoteWork").
_NAME = re.compile(r"\b(?=\w*(?:_|[a-z][A-Z]))\w{3,}\b")
_BLANK = re.compile(r"(\n[ \t]*\n+)")

SYSTEM = """\
You translate paragraphs of a research report into {language} for a university student.
Write natural, plain {language}. Keep every number exactly as written, with the same decimal \
point. Keep word for word every name in backticks, every column name, citation, licence name, \
dataset title and URL. Keep the markdown marks (#, -, *, **, >) where they are.
The paragraphs are a JSON list. Answer with only a JSON object {{"paragraphs": [...]}} holding \
the translations in the same order, one for each paragraph."""


def held(text: str) -> Counter[str]:
    """What a translation must keep: numbers, names in backticks and column-like names."""
    found = Counter(n.rstrip(".,") for n in _NUMBER.findall(text))
    found.update(_CODE.findall(text))
    found.update(_NAME.findall(_CODE.sub(" ", text)))
    return found


def faithful(source: str, translation: str) -> bool:
    """Whether ``translation`` keeps what ``source`` holds, no more and no less."""
    return bool(translation.strip()) and held(source) == held(translation)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def blocks(text: str) -> list[tuple[str, bool]]:
    """The text cut at blank lines, each part with whether it is sent for translation. A fenced
    block, with its blank lines, is one part that is never sent; so are a table and the blank
    lines themselves."""
    parts: list[tuple[str, bool]] = []
    fence: list[str] | None = None
    for part in _BLANK.split(text):
        if fence is not None:
            fence.append(part)
            if part.count("```") % 2:
                parts.append(("".join(fence), False))
                fence = None
            continue
        if part.count("```") % 2:
            fence = [part]
            continue
        lines = [line.strip() for line in part.splitlines() if line.strip()]
        sent = bool(lines) and not all(line.startswith("|") for line in lines)
        sent = sent and "```" not in part and bool(re.search(r"[A-Za-z]{3}", part))
        parts.append((part, sent))
    if fence is not None:
        parts.append(("".join(fence), False))
    return parts


async def run_language(db: AsyncSession, run: ResearchRun) -> str:
    """The language the run's project is read in, as the run was admitted with it."""
    _, sections = await run_settings(db, run.id, run.project_id)
    return (sections.get("general") or {}).get("language", "en")


async def translate(db: AsyncSession, app_state, run: ResearchRun, text: str) -> str:
    """``text`` in the run's language, paragraph by paragraph; as written in English when the
    project is read in English, the run has no tokens left or no model can be reached."""
    language = await run_language(db, run)
    if language not in LANGUAGES:
        return text
    parts = blocks(text)
    wanted = {_digest(p) for p, sent in parts if sent}
    kept = await _kept(db, run, language, wanted)
    missing = [p for p, sent in parts if sent and _digest(p) not in kept]
    for batch in _batches(list(dict.fromkeys(missing))):
        if run.tokens_used >= run.token_budget:
            break
        kept.update(await _translate_batch(db, app_state, run, language, batch))
    return "".join(kept.get(_digest(p), p) if sent else p for p, sent in parts)


async def _kept(db, run, language, digests) -> dict[str, str]:
    if not digests:
        return {}
    rows = await db.execute(
        select(TextTranslation.source_sha256, TextTranslation.text).where(
            TextTranslation.run_id == run.id,
            TextTranslation.language == language,
            TextTranslation.source_sha256.in_(digests),
        )
    )
    return dict(rows.all())


def _batches(paragraphs: list[str]) -> list[list[str]]:
    batches: list[list[str]] = []
    size = 0
    for p in paragraphs:
        if batches and size + len(p) <= CALL_CHARS:
            batches[-1].append(p)
            size += len(p)
        else:
            batches.append([p])
            size = len(p)
    return batches


async def _translate_batch(db, app_state, run, language, batch) -> dict[str, str]:
    """One call for ``batch``; every paragraph is kept, translated or as written."""
    try:
        config = await role_config(db, app_state.secret_box, "stage")
    except APIError:
        return {}
    if not config.base_url:
        return {}
    body = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": SYSTEM.format(language=LANGUAGES[language])},
            {"role": "user", "content": json.dumps(batch, ensure_ascii=False)},
        ],
    }
    key = config.api_key.get_secret_value() if config.api_key else ""
    client = provider_client(app_state, app_state.settings)
    try:
        response = await client.post(
            config.base_url.rstrip("/") + "/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {key}"},
        )
    except httpx.HTTPError as exc:
        logger.warning("translation call failed: %s", type(exc).__name__)
        return {}
    if not response.is_success:
        logger.warning("translation call refused: %s", response.status_code)
        return {}
    said = _paragraphs(response, len(batch))
    usage = response_usage(response) or {}
    tokens = (int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0))
    out: dict[str, str] = {}
    rows = []
    for i, source in enumerate(batch):
        translation = said[i] if said is not None else None
        ok = translation is not None and faithful(source, translation)
        text = _edges(source, translation) if ok else source
        out[_digest(source)] = text
        rows.append(
            TextTranslation(
                id=uuid4(),
                run_id=run.id,
                language=language,
                source_sha256=_digest(source),
                text=text,
                translated=ok,
                tokens_used=sum(tokens) if i == 0 else 0,
                created_at=datetime.now(UTC),
            )
        )
    db.add_all(rows)
    if sum(tokens):
        part = Part("stage", config.provider, config.model, *tokens)
        await record_translation_usage(db, run, rows[0].id, part)
    await recompute_run_tokens(db, run)
    await db.commit()
    return out


def _paragraphs(response: httpx.Response, count: int) -> list[str] | None:
    """The translated paragraphs of the answer, or None when it holds no list of ``count``."""
    try:
        content = response.json()["choices"][0]["message"]["content"]
        found = json.loads(content.strip().removeprefix("```json").strip("`").strip())
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None
    paragraphs = found.get("paragraphs") if isinstance(found, dict) else None
    if not isinstance(paragraphs, list) or len(paragraphs) != count:
        return None
    return [p if isinstance(p, str) else "" for p in paragraphs]


def _edges(source: str, translation: str) -> str:
    """The translation with the blank space around the paragraph as the source has it."""
    lead = source[: len(source) - len(source.lstrip())]
    tail = source[len(source.rstrip()) :]
    return f"{lead}{translation.strip()}{tail}"
