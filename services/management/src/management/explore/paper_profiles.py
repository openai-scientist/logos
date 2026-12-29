"""Build research profiles using the same model as Explore."""

import json
import re

from management.explore.paper_answers import complete
from management.papers import client
from management.papers.profiles import Profile
from management.workspace.data import formulator


async def generate(state, db, project_id, file_id, sha, user_id):
    async with client.client_for(state) as http:
        response = await http.post(
            f"/profile-input/{file_id}", params={"project_id": str(project_id)}
        )
        response.raise_for_status()
        excerpts = response.json()["items"]
    model = await formulator.model(db, state, project_id, user_id)
    raw = await complete(
        state,
        model,
        "Extract a research profile as a JSON object. Do not guess; use empty strings, arrays, "
        "or null for unstated values. Each key_findings item must have text, page and chunk_id "
        "from the supplied excerpt. Summary is at most 120 words. Schema: "
        + json.dumps(Profile.model_json_schema()),
        json.dumps(excerpts, ensure_ascii=False),
    )
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    profile = Profile.model_validate_json(raw)
    pages = {item["chunk_id"]: item.get("page") for item in excerpts}
    for finding in profile.key_findings:
        if finding.chunk_id not in pages or finding.page != pages[finding.chunk_id]:
            raise ValueError("Profile finding has no matching source chunk and page")
    return profile, model.model
