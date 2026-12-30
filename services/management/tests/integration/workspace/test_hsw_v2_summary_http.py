"""The studio summary is scoped to the selected run and does not append records."""

from tests.integration.workspace.helpers import records, study, workspace


async def test_summary_run_isolation_and_read_only(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        base = f"{s.base}/{ws['id']}"

        async def start(title):
            result = await client.post(
                f"{base}/runs",
                json={"title": title, "question_intake": {"mode": "literature_only"}},
                headers=s.headers,
            )
            assert result.status_code == 201, result.text
            return result.json()["data"]["id"]

        async def post(run, path, body):
            result = await client.post(
                f"{base}/question/{path}?run_id={run}", json=body, headers=s.headers
            )
            assert result.status_code == 201, result.text
            return result.json()["data"]

        old = await start("Earlier")
        empty = await client.get(f"{base}/question/studio-summary", params={"run_id": old})
        assert empty.status_code == 200, empty.text
        assert empty.json()["data"]["questions"] == []
        assert empty.json()["data"]["hypotheses"] == []
        q = await post(
            old,
            "questions",
            {
                "text": "How many people responded?",
                "kind": "describe",
                "family": "describe",
                "why_it_matters": "Understand participation",
            },
        )
        hypothesis = await post(
            old,
            "hypotheses",
            {
                "question_id": q["id"],
                "form": "description",
                "statement": "Most invited people respond.",
                "refuted_if": "Few respond.",
            },
        )
        await post(
            old,
            "purpose",
            {"use": "Plan recruitment", "if_a": "Expand recruitment", "if_b": "Keep the plan"},
        )
        await post(old, "protocol", {"include": ["Relevant"], "queries": ["participation"]})
        await post(
            old,
            "sources",
            {
                "title": "Participation study",
                "text": "Participation varied.",
                "quote": "Participation varied.",
                "criterion": "Relevant",
                "reason": "Directly relevant",
            },
        )
        finished = await client.post(
            f"{base}/runs/{old}/finish",
            json={"status": "stopped", "reason": "Done"},
            headers=s.headers,
        )
        assert finished.status_code == 200, finished.text
        live = await start("Current")
        current = await post(
            live,
            "questions",
            {"text": "How many later responses?", "kind": "describe", "family": "describe"},
        )
        before = [(r.id, r.seq) for r in await records(harness, ws["id"])]
        for run, expected, excluded in ((old, q, current), (live, current, q)):
            result = await client.get(f"{base}/question/studio-summary", params={"run_id": run})
            assert result.status_code == 200, result.text
            data = result.json()["data"]
            assert set(data) == {"context", "questions", "hypotheses", "evidence", "review"}
            assert [x["detail"]["id"] for x in data["questions"]] == [expected["id"]]
            assert excluded["id"] not in str(data["questions"])
            phase_response = await client.get(f"{base}/phases", params={"run_id": run})
            assert phase_response.status_code == 200, phase_response.text
            exits = {row["step"]: row for row in data["review"]["exit_requirements"]}
            for phase in phase_response.json()["data"]["phases"]:
                checks = {c["name"]: c for c in exits[phase["key"]]["checks"]}
                step = exits[phase["key"]]
                for check in phase["exit"]:  # a step that does not apply says so for each check
                    said = checks[check["key"]]["why"] if step["applicable"] else step["why_not"]
                    assert said == check["why"]
            if run == old:
                assert data["context"]["purpose"]["use"] == "Plan recruitment"
                assert "Participation study" in str(data["evidence"])
                assert data["hypotheses"][0]["detail"]["id"] == hypothesis["id"]
                assert data["questions"][0]["hypothesis_ids"] == [hypothesis["id"]]
        bad = await client.get(f"{base}/question/studio-summary", params={"run_id": "wrong"})
        assert bad.status_code == 409
        assert [(r.id, r.seq) for r in await records(harness, ws["id"])] == before
