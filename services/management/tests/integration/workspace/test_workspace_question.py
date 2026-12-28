"""A question Workspace through the API: it reads the project's data Workspace, a person
proposes and chooses a question, the handoff waits for that choice, going back needs a reason,
and nothing is written to the data Workspace."""

from management.workspace import report
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    intake_of,
    open_data,
    records,
    study,
    workspace,
)
from tests.integration.workspace.test_workspace_data import _job, table


async def test_a_question_is_proposed_chosen_and_handed_on(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        data = await workspace(client, s)
        ws = await workspace(client, s, kind="question", name="Questions")
        base = f"{s.base}/{ws['id']}/question"
        phases_url = f"{s.base}/{ws['id']}/phases"

        progress = (await client.get(f"{base}/progress")).json()["data"]
        assert progress["data"]["workspace_id"] == data["id"]
        wrong_kind = await client.get(f"{s.base}/{data['id']}/question/progress")
        assert wrong_kind.status_code == 409, wrong_kind.text
        # nothing held out yet: no rows, and nothing said about a seal
        assert progress["data"]["held_out"] == {
            "rows": None,
            "late_seal": None,
            "rows_seen": None,
            "unseen": 0,
        }
        flow = (await client.get(phases_url)).json()["data"]
        assert [p["key"] for p in flow["phases"]][0] == "context"

        refused = await client.get(f"{base}/handoff")
        assert refused.status_code == 422, refused.text

        proposed = await client.post(
            f"{base}/questions",
            json={"text": "What share of clients subscribe?", "kind": "describe",
                  "family": "describe"},
            headers=s.headers,
        )  # fmt: skip
        assert proposed.status_code == 201, proposed.text
        question = proposed.json()["data"]
        assert question["ceiling"] == "describe"

        chosen = await client.post(
            f"{base}/questions/{question['id']}/choose",
            json={"reason": "the goal of the study"},
            headers=s.headers,
        )
        assert chosen.status_code == 201, chosen.text
        assert chosen.json()["data"]["main"] is True

        # a question of how much owes no hypothesis
        draft = await client.get(f"{base}/handoff")
        assert draft.status_code == 200 and "holds no hypothesis" not in draft.text, draft.text

        # the phases go in order, each once its minimum holds
        skip = await client.post(
            phases_url, json={"to": "literature", "summary": "framed"}, headers=s.headers
        )
        assert skip.status_code == 422 and "goes on to" in skip.text, skip.text
        for stop, choice in (("goal", "decide where to call"), ("sensitive", "no")):
            said = await client.post(
                f"{base}/decisions", json={"stop": stop, "subject": "study", "choice": choice},
                headers=s.headers,
            )  # fmt: skip
            assert said.status_code == 201, said.text
        preview = await client.get(f"{phases_url}/preview", params={"to": "question"})
        assert preview.status_code == 200, preview.text
        carried = preview.json()["data"]["carried"]
        forward = await client.post(
            phases_url, json={"to": "question", "summary": "framed"}, headers=s.headers
        )
        assert forward.status_code == 201, forward.text
        assert forward.json()["data"]["carried"] == carried
        progress = (await client.get(phases_url)).json()["data"]
        assert progress["current"] == "question"
        assert progress["summaries"][-1]["text"] == "framed"
        assert progress["limitations"] == carried
        back = await client.post(
            phases_url, json={"to": "context", "summary": "back"}, headers=s.headers
        )
        assert back.status_code == 422, back.text

    kinds = [r.object_kind for r in await records(harness, ws["id"]) if r.object_kind]
    assert "question.question" in kinds and "question.decision" in kinds
    assert not any(
        (r.object_kind or "").startswith("question.") for r in await records(harness, data["id"])
    )


async def _checked_data(harness, client, s) -> dict:
    """A data Workspace whose checks ran on the bank table: a data version with its columns."""
    data = await workspace(client, s)
    uploaded = await upload_dataset(
        client, s.session, s.project["id"], content=table(), filename="bank.csv"
    )
    version_id = await intake_of(client, s, uploaded.json()["data"])
    await open_data(client, s, data, version_id, outcome="y")
    await _job(
        harness,
        client,
        f"{s.base}/{data['id']}/data",
        await client.post(
            f"{s.base}/{data['id']}/data/checks",
            json={"dataset_version_id": version_id, "outcome": "y", "positive": "yes"},
            headers=s.headers,
        ),
    )
    return data


async def test_an_effect_question_goes_through_every_phase_to_its_handoff(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        await _checked_data(harness, client, s)
        ws = await workspace(client, s, kind="question", name="Questions")
        base = f"{s.base}/{ws['id']}/question"
        phases_url = f"{s.base}/{ws['id']}/phases"

        async def post(path, body=None, status=201):
            answer = await client.post(f"{base}{path}", json=body or {}, headers=s.headers)
            assert answer.status_code == status, answer.text
            return answer.json().get("data")

        async def phase(key):
            got = (await client.get(phases_url)).json()["data"]["phases"]
            return next(p for p in got if p["key"] == key)

        def decide(stop, choice, known=True):
            return post(
                "/decisions",
                {"stop": stop, "subject": "study", "choice": choice, "known": known},
            )

        effect = {
            "text": "Does an earlier contact raise subscription?",
            "kind": "effect",
            "family": "effect",
            "targets": {"exposure": ["pdays"], "outcome": ["y"]},
        }
        await post("/purpose", {"use": "decide where to call", "if_a": "call", "if_b": "Call"})
        frame = await phase("context")
        assert frame["warnings"] and frame["purpose"]["same_action"] is True
        await post(
            "/purpose",
            {"use": "decide where to call", "if_a": "call recent clients", "if_b": "call all"},
        )
        assert (await phase("context"))["warnings"] == []
        await decide("sensitive", "", known=False)  # "I don't know": the checklist is asked
        assert {e["key"]: e["met"] for e in (await phase("context"))["exit"]}["ethics"] is False
        for key in ("purpose", "identify", "harm", "overreach", "transparency"):
            await post(
                "/decisions",
                {"stop": "ethics", "subject": key, "choice": "no personal identifiers"},
            )
        await decide("domain", "a bank's phone campaign for term deposits")
        assert (await phase("context"))["state"] == "done"

        # a question names only columns of the data version
        unknown = await client.post(
            f"{base}/questions",
            json={**effect, "targets": {"exposure": ["no_such_column"], "outcome": ["y"]}},
            headers=s.headers,
        )
        assert unknown.status_code == 422 and "no_such_column" in unknown.text, unknown.text
        question = await post("/questions", effect)
        # the data stage's clean version is not verified: ready for exploration only
        assert question["ceiling"] == "explore"
        assert any("exploration" in r for r in question["ceiling_reasons"])
        progress = (await client.get(f"{base}/progress")).json()["data"]["data"]
        assert progress["readiness"] == "exploration" and progress["domain_known"]

        threats = (await phase("hypothesis"))["exit"]
        met = {e["key"]: e["met"] for e in threats}
        assert (met["standing"], met["threats"], met["reviewed"], met["falsifiable"]) == (
            False, False, False, True)  # fmt: skip
        question = await post(
            f"/questions/{question['id']}/threats",
            {"threats": ["age confounds both"], "rivals": ["seasonality"]},
        )
        await decide("rivals", "reviewed")
        met = {e["key"]: e["met"] for e in (await phase("synthesis"))["exit"]}
        assert met["related"] is False  # an effect question draws its graph
        arrows = [{"cause": "pdays", "effect": "y"}, {"cause": "age", "effect": "pdays"},
                  {"cause": "age", "effect": "y"}]  # fmt: skip
        await post(f"/questions/{question['id']}/sketch", {"edges": arrows[:2] + [
            {"cause": "y", "effect": "age"}]}, status=422)  # fmt: skip
        await post(f"/questions/{question['id']}/sketch", {"edges": arrows})
        met = {e["key"]: e["met"] for e in (await phase("hypothesis"))["exit"]}
        assert (met["standing"], met["threats"], met["reviewed"], met["falsifiable"]) == (
            False, True, True, True)  # fmt: skip
        related = await phase("synthesis")
        assert {e["key"]: e["met"] for e in related["exit"]}["related"] is True
        assert len(related["unsourced"][question["id"]]) == 3

        body = {
            "question_id": question["id"],
            "form": "effect",
            "statement": "A recent contact raises subscription.",
            "prediction": "> 0",
            "columns": {"exposure": ["pdays"], "outcome": ["y"]},
            # the size that matters, as the researcher gave it: a directed hypothesis needs it
            "sesoi": {"value": 0.02, "metric": "risk difference", "source": "the researcher"},
        }
        await post("/protocol", {"include": ["phone campaigns"], "exclude": ["no outcome"]})
        read = await post(
            "/sources",
            {
                "criterion": "phone campaigns",
                "title": "Recency in phone campaigns",
                "text": "Clients contacted recently subscribe more often than others.",
                "quote": "contacted recently subscribe more often",
                "reason": "same kind of campaign",
            },
        )
        assert read["quote_checked"] is True
        literature = await phase("literature")
        assert literature["prisma"]["included"] == 1 and literature["unappraised"] == [read["id"]]
        await post(
            "/appraisals",
            {"card": read["id"], "design": "observational", "risk_of_bias": "some concerns",
             "applies": "partly", "why": "another bank"},
        )  # fmt: skip
        met = {e["key"]: e["met"] for e in (await phase("literature"))["exit"]}
        assert (met["protocol"], met["screened"], met["quotes"]) == (True, True, True)
        assert {e["key"]: e["met"] for e in (await phase("synthesis"))["exit"]}["appraised"]
        chain = {"theory": "Recency", "theory_grounds": [read["id"]], "mechanism": "memory"}
        await post("/hypotheses", {**body, "refuted_if": "mine", "chain": chain}, status=422)
        hypothesis = await post("/hypotheses", {**body, "chain": chain})
        assert hypothesis["refuted_if"].startswith("The claim is wrong if the association of pdays")
        assert hypothesis["zone"] == [None, 0.0]  # under the size that matters is not refuted
        assert hypothesis["look"] in ("before", "after")
        registry = (await client.get(f"{base}/evidence")).json()["data"]
        by_id = {e["id"]: e for e in registry["entries"]}
        assert by_id[read["id"]]["type"] == "literature"
        assert by_id[read["id"]]["verification"] == "verified"
        assert by_id[hypothesis["id"]]["type"] == "inference"
        assert registry["counts"]["by_type"]["literature"] == 1
        await post("/hypotheses", {**body, "statement": "Recency only marks clients who were "
                                   "already keen: it adds nothing once past campaigns are held",
                                   "rival": True, "chain": chain,
                                   "rival_prediction": "no rise past campaigns"})  # fmt: skip
        done = {e["key"]: e for e in (await phase("hypothesis"))["exit"]}
        assert done["standing"]["met"] is True, done["standing"]["why"]
        assert "no main question" in done["challenged"]["why"]  # it waits for the choice

        critique = await post("/critique")
        assert critique["state"] == "not_independent"  # the critic is the assistant's model
        check = await phase("critique")
        assert {e["key"]: e["met"] for e in check["exit"]}["critique"] is True
        # nobody said at the data stage whether pdays is known before the outcome
        items = {i["key"]: i["met"] for i in check["feasibility"][question["id"]]}
        assert items["time:pdays"] is None and items["columns"] is True
        # the checks ran with y as the outcome: none of its checks waits to run
        assert "outcome_checks" not in items and question["id"] in check["data_issues"]
        assert {e["key"]: e["met"] for e in check["exit"]}["feasible"] is False

        assert (await client.get(f"{base}/handoff")).status_code == 422  # nobody chose yet
        chosen = await post(f"/questions/{question['id']}/choose", {"reason": "the goal"})
        # choosing is not what the reviewer read: the review stays current
        assert (await phase("critique"))["critique"] == "not_independent"
        await decide("ethics_review", "answers still hold")  # the study may be sensitive
        draft = await client.get(f"{base}/handoff")
        assert draft.status_code == 200, draft.text
        handed = draft.json()["data"]
        assert handed["question"]["id"] == chosen["id"]
        assert len(handed["hypotheses"]) == 2
        assert handed["question"]["feasibility"]
        assert len(handed["question"]["dag"]) == 3
        assert handed["purpose"]["if_b"] == "call all"
        assert handed["hypotheses"][0]["confirm_on"] in (
            "the same rows",
            "unseen rows",
            "new data or a replication",
        )
        # design takes it only after a review by another model, with the data's handoff pinned
        missing = {c["name"] for level in handed["readiness"]["levels"]
                   for c in level["conditions"] if not c["holds"]}  # fmt: skip
        assert handed["readiness"]["level"] is None and missing == {"critique", "data"}
        runs_url = f"{s.base}/{ws['id']}/runs"
        run = await client.post(runs_url, json={"title": "Hand on"}, headers=s.headers)
        finish = f"{runs_url}/{run.json()['data']['id']}/finish"
        refused = await client.post(finish, json={"status": "completed"}, headers=s.headers)
        assert refused.status_code != 200, refused.text
        assert not [r for r in await records(harness, ws["id"])
                    if r.object_kind == "question.handed"]  # fmt: skip

        edited = await client.patch(
            f"{base}/questions/{chosen['id']}",
            json={"text": "Does a recent contact raise subscription?"},
            headers=s.headers,
        )
        assert edited.status_code == 201, edited.text
        assert edited.json()["data"]["chosen_by"] is None  # a change of meaning loses the choice

        # what the Workspace adds up to: every phase, takeaways led by what is still open,
        # every analysis drawable or saying why it is empty, every file made from it
        url = f"{s.base}/{ws['id']}/results"
        made = (await client.get(url)).json()["data"]
        o = made["overview"]
        assert [p["key"] for p in made["phases"]][0] == "context"
        # the edit took the choice away: the results say so instead of the old question
        assert made["first_screen"]["what_it_is"] == "No question is chosen yet"
        importance = [t["importance"] for t in o["takeaways"]]
        assert importance == sorted(importance, reverse=True)
        # every warning of the highest importance reaches the first screen
        top = [t["importance"] for t in made["first_screen"]["most_important"]]
        assert top and top.count(5) == importance.count(5)
        assert o["failed"] == []
        # every number of a takeaway is found in the cells it names, by the report's own checker
        for t in o["takeaways"]:
            looked = report._looked_up({"text": t["text"], "from": t.get("basis") or []}, o)
            assert "not_found" not in looked and "why" not in looked, (t["text"], looked)
        flow = {r["stage"]: r["count"] for r in
                next(a for a in o["analyses"] if a["key"] == "search_flow")["rows"]}  # fmt: skip
        parts = ("not_screened", "awaiting_next_round", "unavailable", "excluded_found",
                 "included_found")  # fmt: skip
        assert sum(flow[k] for k in parts) == flow["found"]
        assert flow["included"] == flow["included_found"] + (
            flow["not_from_a_search"] - (flow["excluded"] - flow["excluded_found"])
        )
        assert all(a["rows"] or a["empty"] for a in o["analyses"])
        assert {"hypotheses", "objections", "search_flow"} <= {a["key"] for a in o["analyses"]}
        one = await client.get(f"{url}/analyses/hypotheses")
        assert one.status_code == 200 and len(one.json()["data"]["rows"]) == 2, one.text
        for f in o["take_away"]:
            got = await client.get(f"{url}/files/{f['name']}")
            # no search ran here: the reference files are empty, the rest are not
            assert got.status_code == 200, (f["name"], got.text)
            assert got.content or f["name"].startswith("references"), f["name"]
        # a kept version reads back as kept, and gives its files from what was kept
        kept = await client.post(f"{url}/keep", headers=s.headers)
        assert kept.status_code == 200 and kept.json()["data"]["kept"], kept.text
        first = kept.json()["data"]["versions"][0]
        old = (await client.get(url, params={"version": first["version"]})).json()["data"]
        assert old["version"] == first["version"] and old["overview"]["takeaways"]
        got = await client.get(f"{url}/files/report.md", params={"version": first["version"]})
        assert got.status_code == 200 and got.content, got.text
        # a later keep adds a version and leaves the older one readable, hash and all
        changed = await client.patch(
            f"{base}/questions/{edited.json()['data']['id']}",
            json={"text": "Does a recent contact raise subscription in spring?"},
            headers=s.headers,
        )
        assert changed.status_code == 201, changed.text
        again = await client.post(f"{url}/keep", headers=s.headers)
        versions = again.json()["data"]["versions"]
        assert len(versions) == 2 and versions[1]["sha256"] == first["sha256"], versions
        still = (await client.get(url, params={"version": first["version"]})).json()["data"]
        assert still["overview"] == old["overview"]
        newer = await client.get(f"{url}/files/report.md", params={"version": first["version"]})
        assert newer.content == got.content
