"""Background titles for Project Explore sessions."""

import asyncio
import re

import httpx
from sqlalchemy import select, update

from management.explore.models import ProjectExploreSession, ProjectExploreStep
from management.workspace.data import formulator


def fallback(question: str) -> str:
    text = " ".join(question.split())
    text = re.sub(r"^(?:show me|please show me)\s+", "", text, flags=re.I)
    text = text.strip(" \"'.,!?;:")
    if len(text) > 60:
        text = text[:61].rsplit(" ", 1)[0] or text[:60]
    return text[:1].upper() + text[1:] if text else "New analysis"


async def generate(state, question, names, project_id, user_id):
    try:
        async with state.session_factory() as db:
            model = await formulator.model(db, state, project_id, user_id)
        prompt = (
            "Create a concise analysis title of 3 to 7 words in English, in title case. "
            "Name the subject "
            "and, if short, the dataset. Maximum 60 characters. No quotes or trailing "
            "punctuation. Never include personal data or cell values; only column and "
            "dataset names may be included. Return only the title."
        )
        async with httpx.AsyncClient(timeout=state.settings.explorer_timeout_seconds) as client:
            response = await client.post(
                model.base_url.rstrip("/") + "/chat/completions",
                headers={"Authorization": f"Bearer {model.api_key}"},
                json={
                    "model": model.model,
                    "messages": [
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": f"Question: {question}\nDatasets: {names}"},
                    ],
                },
            )
            response.raise_for_status()
            answer = response.json()
            usage = answer.get("usage") or {}
            await formulator.book(
                state,
                model,
                {
                    "input_tokens": usage.get("prompt_tokens"),
                    "output_tokens": usage.get("completion_tokens"),
                },
            )
            title = answer["choices"][0]["message"]["content"].strip().strip("\"' .,!?;:")
            if not title or len(title) > 60 or not 3 <= len(title.split()) <= 7:
                raise ValueError("invalid title")
            return title
    except Exception:  # noqa: BLE001 - title generation must not fail the answer
        return fallback(question)


async def run(
    state, session_id, expected_title, expected_source, question, names, project_id, user_id
):
    title = await generate(state, question, names, project_id, user_id)
    async with state.session_factory() as db:
        await db.execute(
            update(ProjectExploreSession)
            .where(
                ProjectExploreSession.id == session_id,
                ProjectExploreSession.title_source == expected_source,
                ProjectExploreSession.title == expected_title,
            )
            .values(title=title, title_source="auto")
        )
        await db.commit()


def start(state, session, question, names, user_id):
    asyncio.create_task(
        run(
            state,
            session.id,
            session.title,
            session.title_source,
            question,
            names,
            session.project_id,
            user_id,
        )
    )


async def start_for_step(state, step_id):
    from management.explore import service

    async with state.session_factory() as db:
        step = await db.get(ProjectExploreStep, step_id)
        if step is None or step.status != "ok":
            return
        session = await db.get(ProjectExploreSession, step.session_id)
        if session is None or session.title_source not in ("default", "data"):
            return
        question = (
            await db.scalar(
                select(ProjectExploreStep.question)
                .where(ProjectExploreStep.session_id == session.id)
                .order_by(ProjectExploreStep.created_at, ProjectExploreStep.id)
                .limit(1)
            )
            or step.question
        )
        names = await service.dataset_names(db, session)
    start(state, session, question, names, step.created_by)
