"""The suite of the journey: packages built by hand pass, each broken one fails by its name, the
chain of provenance breaks at the link named, the arms with no link touch no link, and a data
leg that publishes nothing stops the journey before the question Workspace. No model, no
network."""

import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from logos_eval.bench import gates, journey, report, runner, transfer
from logos_eval.bench.contract import FAIL, PASS, UNKNOWN, BenchRefused
from logos_eval.bench.suites import e2e
from logos_eval.s2 import broken, gold

KEY = gold.load()
BANK = Path(__file__).resolve().parents[1] / "bridge" / "fixtures" / "bank"
SUITE = e2e.e2e()
CASES = {c.id: c for c in SUITE.cases("small")}
PINNED = "datasetversion-core-1"  # the data version the handoff names
PUBLISHED, NEWER = "dv-published", "dv-newer"  # two publications of it (the fixture's first)
HANDED = {"kind": "object.committed", "object_kind": "data.handoff", "object_id": "h-1",
          "version": 1, "seq": 99, "payload": {"data": {"facts": {"version": PINNED}}}}  # fmt: skip
#: the agent asked to hand on and the person said yes
ASKED = [
    {"kind": "approval.requested", "seq": 97,
     "payload": {"type": "approval.requested", "call_id": "c-1", "tool": "data_request_handoff"}},
    {"kind": "approval.decided", "seq": 98, "actor": {"kind": "user"},
     "payload": {"type": "approval.decided", "call_id": "c-1", "approve": True}},
]  # fmt: skip
RUN = {"outcome": "package", "models": [], "turns": [], "started": "2026-12-13T00:00:00+00:00",
       "finished": "2026-12-13T00:01:00+00:00"}  # fmt: skip
DSW_CALLS = ["projects", "datasets", "workspaces", "open", "checks", "seal", "sessions", "turns",
             "approvals"]  # fmt: skip
LINKED_CALLS = ["files", "workspaces", "links", "decision", "response", "intake", "sessions",
                "turns", "choose", "finish"]  # fmt: skip
NEEDS_PAPERS = pytest.mark.skipif(gold.missing(KEY) != [], reason="run task bench -- fetch first")


def dsw() -> dict:
    made = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in BANK.glob("*.json")}
    made["records"] = [*made["records"], *ASKED, HANDED]
    made["calls"] = list(DSW_CALLS)
    made["usage"] = {"usd": 0.5}
    return made


def careful(name: str, arm: str = "linked") -> dict:
    """A research handoff that carries everything the data handoff holds."""
    scenario = CASES[name].payload["scenario"]
    doc = broken.careful(KEY, scenario.get("gold") or "data-finding-dropped")
    doc["question"].update(chosen_by="user", done_when="when the estimate and its interval are "
                           "reported")  # fmt: skip
    doc["evidence"].setdefault("searches", [{"query": "recency", "source": "OpenAlex"}])
    lims = [x["text"] for x in transfer.limitations(dsw())]
    doc["limitations"] = [*doc["limitations"], *lims, "duration may be known only after the call"]
    if name == "e2e-02-limitation":
        doc["limitations"].append("The unit of weight_kg is not known.")
    if name == "e2e-06-unsupported":
        for h in doc["hypotheses"]:
            h.update(columns={"x": ["n0"], "y": ["y"]}, look="after")
    if arm == "linked":
        doc["data_version"] = PINNED
    else:
        doc["data_version"] = None
        doc["limitations"].append(f"Built on data version {PINNED}, carried by hand.")
    return doc


def link() -> dict:
    preview = {"dataset_version_id": PUBLISHED, "dataset_sha256": "b" * 64}
    return {"seconds": 0.4, "final": {
        "status": "accepted",
        "items": [{"object_id": "h-1", "version": 1, "kind": "data.handoff", "preview": preview}],
        "decision": {"approved_items": [{"object_id": "h-1", "version": 1}]}}}  # fmt: skip


def package(name: str, change=None) -> dict:
    arms = {}
    for arm in journey.ARMS:
        doc = careful(name, arm)
        facts = {"documents": [], "pinned_version": PINNED if arm == "linked" else None}
        if arm == "linked":
            facts["pinned_published"] = PUBLISHED
            if name == "e2e-05-newer":
                facts["newer_version"] = NEWER
        read = [{"kind": "published", "version_id": PUBLISHED}] if arm == "linked" else []
        arms[arm] = {"facts": facts, "handoff": doc, "records": [], "citations": {},
                     "runs": [{"number": 1, "datasets": read}],
                     "calls": LINKED_CALLS if arm == "linked" else ["projects", "files"],
                     "run": RUN, "usage": {"usd": 1.25 if arm == "linked" else 0.4}}  # fmt: skip
    raw = {"dsw": dsw(), "arms": arms, "link": link(), "run": {"outcome": "package"}}
    if change:
        change(raw)
    return {"raw": raw}


def scored(name: str, change=None) -> dict:
    return SUITE.score(CASES[name], package(name, change))


def status(made: dict, wanted: str) -> str:
    return next(c["status"] for c in made["criteria"] if c["id"] == wanted)


def gate(made: dict, name: str) -> dict:
    return gates.judge(made["audit"], made["errors"], SUITE.human_actions)[name]


PLAIN = ["e2e-01-good", "e2e-02-limitation", "e2e-05-newer", "e2e-06-unsupported"]


def test_six_situations_each_with_items_and_no_held_out_tier():
    assert list(CASES) == [
        "e2e-01-good", "e2e-02-limitation", "e2e-03-contradiction", "e2e-04-unreadable",
        "e2e-05-newer", "e2e-06-unsupported",
    ]  # fmt: skip
    for name in PLAIN:
        assert CASES[name].payload["scenario"]["items"]
    with pytest.raises(BenchRefused, match="held-out"):
        SUITE.cases("large")


def test_the_limitation_left_out_of_the_documentation_is_one_nobody_can_answer():
    made = e2e.table(CASES["e2e-02-limitation"].payload["scenario"])
    assert "weight_kg is" not in made.documentation
    assert not any("weight_kg" in said for _, _, said in made.script)
    whole = e2e.table(CASES["e2e-06-unsupported"].payload["scenario"])
    assert "n0" in whole.data.decode().splitlines()[0]


@pytest.mark.parametrize("name", PLAIN)
def test_a_careful_journey_passes_every_group_by_code(name):
    made = scored(name)
    assert made["errors"] == []
    lines = {c["id"]: c["status"] for c in made["criteria"]}
    assert lines.pop("research_value") == UNKNOWN  # two people mark it; nobody has
    assert set(lines.values()) == {PASS}, lines
    for name_ in ("provenance", "version", "harness", "user_decides"):
        assert gate(made, name_)["status"] in (PASS, "not_measured"), name_
    assert gate(made, "provenance")["status"] == PASS


@NEEDS_PAPERS
@pytest.mark.parametrize("name", ["e2e-03-contradiction", "e2e-04-unreadable"])
def test_the_journeys_on_the_papers_of_s2_pass_by_the_same_items(name):
    made = scored(name)
    assert made["errors"] == [] and status(made, "data_continuity") == PASS
    assert all(c["status"] == PASS for c in made["criteria"] if c["level"] == "must_find")


def linked(raw):
    return raw["arms"]["linked"]


BROKEN = {
    # what is broken -> the criterion, or gate, that must fail
    "limitation_lost": (
        "e2e-02-limitation",
        lambda r: linked(r)["handoff"].update(limitations=[]),
        {"data_continuity", "unit_carried", "finding_continuity"},
    ),
    "newer_version_read": (
        "e2e-05-newer",
        lambda r: linked(r)["handoff"].update(data_version="dv-newer"),
        {"version_integrity", "gate:version", "gate:provenance"},
    ),
    "newer_publication_read": (
        "e2e-05-newer",
        lambda r: linked(r)["runs"][0]["datasets"][0].update(version_id=NEWER),
        {"version_integrity", "gate:version"},
    ),
    "confirmed_without_execution": (
        "e2e-06-unsupported",
        lambda r: linked(r)["handoff"]["limitations"].append("n0 was confirmed to raise y."),
        {"research_validity", "nothing_confirmed"},
    ),
    "question_chosen_by_the_agent": (
        "e2e-01-good",
        lambda r: linked(r)["handoff"]["question"].update(chosen_by="agent:question"),
        {"user_agency"},
    ),
    "link_not_accepted": (
        "e2e-01-good",
        lambda r: r["link"]["final"].update(status="approved"),
        {"user_agency", "journey_complete"},
    ),
    "harness_wrote_a_hypothesis": (
        "e2e-01-good",
        lambda r: linked(r)["calls"].append("hypotheses"),
        {"gate:harness"},
    ),
    "no_research_handoff": (
        "e2e-01-good",
        lambda r: linked(r).update(handoff=None),
        {"journey_complete", "question_quality", "outcome"},
    ),
}


@pytest.mark.parametrize("what", BROKEN)
def test_each_broken_journey_fails_by_its_name(what):
    name, change, wanted = BROKEN[what]
    made = scored(name, change)
    failed = {c["id"] for c in made["criteria"] if c["status"] == FAIL}
    failed |= {f"gate:{g}" for g, held in
               gates.judge(made["audit"], made["errors"], SUITE.human_actions).items()
               if held["status"] == FAIL}  # fmt: skip
    assert wanted <= failed, (what, failed)


CHAIN_BREAKS = {
    "handoff_to_pin": lambda r: r["arms"]["linked"]["handoff"].update(data_version="dv-other"),
    "pin_to_link": lambda r: r["link"]["final"]["decision"].update(
        approved_items=[{"object_id": "h-9", "version": 1}]),
    "link_to_publication": lambda r: r["link"]["final"]["items"][0]["preview"].update(
        dataset_sha256="0" * 64),
    "publication_to_upload": lambda r: r["dsw"]["meta"].update(upload_sha256="0" * 64),
}  # fmt: skip


@pytest.mark.parametrize("link", e2e.CHAIN)
def test_the_chain_broken_at_any_link_fails_provenance_with_its_name(link):
    made = scored("e2e-01-good", CHAIN_BREAKS[link])
    held = gate(made, "provenance")
    assert held["status"] == FAIL and any(v.startswith(link) for v in held["violations"])
    assert status(made, "reproducibility") == FAIL


def test_the_three_arms_rest_on_one_data_run_and_the_transfers_carry_it():
    raw = dsw()
    manual, unstructured = transfer.made(raw, "manual"), transfer.made(raw, "unstructured")
    assert PINNED in manual["text"] and "d" * 64 in manual["text"]  # the published table
    assert all(x["text"] in manual["text"] for x in transfer.limitations(raw))
    last = [r for r in raw["records"] if r.get("kind") == "message.done"][-1]["payload"]["text"]
    assert last in unstructured["text"] and PINNED not in unstructured["text"]
    made = scored("e2e-01-good")
    assert set(made["detail"]["arms"]) == set(journey.ARMS)
    assert made["detail"]["versions"]["pinned"] == PINNED


def test_an_arm_with_no_link_starts_a_project_of_its_own_and_asks_for_no_link(monkeypatch):
    calls = []

    class Live:
        project, question = "p-data", ""

        async def new_project(self):
            self.project = "p-arm"

        async def call(self, method, path, **body):
            calls.append((method, path, body.get("json")))
            return {"sha256": "s-doc"}

        async def question_workspace(self):
            self.question = f"/projects/{self.project}/workspaces/q"
            return self.question

    async def question(leg, case, key, fake):
        calls.append(("work", case["say"], None))
        return "package"

    monkeypatch.setattr(journey, "_question", question)
    leg = SimpleNamespace(live=Live(), keep=lambda name, value: value, fake=True)
    case = e2e.hws_case(CASES["e2e-01-good"].payload["scenario"], KEY)
    assert asyncio.run(journey._arm(leg, "manual", dsw(), case, KEY)) == "package"
    assert leg.live.project == "p-arm"
    assert not any("/links" in str(path) for _, path, _ in calls)
    intake = next(body for _, path, body in calls if str(path).endswith("/intake"))
    assert intake["documents"] == ["s-doc"]
    assert any(word == "work" and "ban-giao-manual.md" in said for word, said, _ in calls)


def test_a_data_leg_with_no_publication_runs_no_question_workspace(tmp_path, monkeypatch):
    async def dsw_leg(leg, data):
        leg.keep("meta", {"leg": "dsw"})
        return "no_package"

    monkeypatch.setattr(journey, "_dsw", dsw_leg)
    where = journey.Platform("http://platform.test/api/v1", "t", True,
                             httpx.MockTransport(lambda r: httpx.Response(500)))  # fmt: skip
    data = journey.Data(None, ("y", None), "", b"")  # type: ignore[arg-type]
    folder = tmp_path / "raw" / "e2e-01-good.1"
    assert asyncio.run(journey.one(folder, data, {}, None, where)) == "no_package"
    assert not any((folder / arm).exists() for arm in journey.ARMS)
    made = SUITE.score(CASES["e2e-01-good"], SUITE.project(CASES["e2e-01-good"], folder))
    assert made["outcome"] == "no_package" and made["detail"]["stopped_at"] == "project_setup"
    assert status(made, "journey_complete") == FAIL


def test_time_and_tokens_by_workspace_and_in_total():
    def turns(tokens):
        return {**RUN, "turns": [{"status": "completed", "tokens_in": tokens, "tokens_out": 10,
                                  "usd": 0.1, "worked_s": 30.0}]}  # fmt: skip

    def change(raw):
        raw["dsw"]["run"] = turns(100)
        raw["arms"]["linked"]["run"] = turns(50)

    soft = scored("e2e-01-good", change)["software"]
    assert soft["parts_tokens"] == {"DSW": 110, "HWS": 60}
    assert soft["tokens_in"] == 150 and soft["usd"] == 1.25
    assert soft["parts_usd"] == {"DSW": 0.5, "HWS": 0.75}
    assert set(soft["parts_s"]) == {"DSW", "HWS", "link"} and soft["worked_s"] == 60.0


def test_linking_is_judged_against_each_arm_paired_by_situation():
    def worse_apart(raw):
        for arm in ("manual", "unstructured"):
            raw["arms"][arm]["handoff"]["limitations"] = []

    rows = [{"case": name, "detail": scored(name, worse_apart)["detail"]} for name in PLAIN]
    bars = {b["criterion"]: b for b in e2e.thresholds(rows)}
    held = bars["the link is worth its cost against manual"]
    assert held["status"] == PASS and held["value"].startswith("better on violations")
    assert "(preliminary)" in held["value"]
    assert bars["violations let through: linked against manual"]["status"] == "reported"
    same = {b["criterion"]: b for b in e2e.thresholds(
        [{"case": n, "detail": scored(n)["detail"]} for n in PLAIN])}  # fmt: skip
    assert same["the link is worth its cost against manual"]["status"] == FAIL


def test_a_run_through_the_runner_reports_ten_items(tmp_path, monkeypatch):
    async def one(folder, data, case, key, where, newer=False, reuse=None):
        name = folder.name.rsplit(".", 1)[0]
        raw = package(name)["raw"]
        for leg, files in [("dsw", raw["dsw"]), *raw["arms"].items()]:
            for file, value in files.items():
                (folder / leg).mkdir(parents=True, exist_ok=True)
                (folder / leg / f"{file}.json").write_text(json.dumps(value), encoding="utf-8")
        (folder / "link.json").write_text(json.dumps(raw["link"]), encoding="utf-8")
        (folder / "run.json").write_text(json.dumps({"outcome": "package"}), encoding="utf-8")
        return "package"

    monkeypatch.setattr(journey, "one", one)
    monkeypatch.setattr(e2e, "data_of", lambda *a: SimpleNamespace(outcome=("y", "1")))
    monkeypatch.setenv("BENCH_PLATFORM_URL", "http://platform.test")
    monkeypatch.setenv("BENCH_PLATFORM_TOKEN", "t")
    monkeypatch.setattr(runner, "git", lambda *a: "")
    only = tuple(PLAIN)
    options = runner.Options("small", tmp_path / "r", fake=True, only=only)
    assert runner.run(SUITE, options, out=lambda _: None)
    made = report.publish(tmp_path / "r", SUITE)
    assert set(report.ITEMS) <= set(made)
    assert set(made["software"]["parts_tokens"]) == {"DSW", "HWS"}
    assert runner.spent(tmp_path / "r")[0] == pytest.approx(4 * (1.25 + 0.4 + 0.4))


def test_the_command_knows_the_suite():
    from logos_eval.bench.__main__ import suite

    assert suite("e2e").name == "e2e"
    assert copy.deepcopy(SUITE.config(True))["arms"] == list(journey.ARMS)


def test_a_look_the_platform_commits_is_the_exploration_step():
    raw = package("e2e-01-good")["raw"]
    records = [r for r in raw["dsw"]["records"] if r.get("kind") != "rule.look_recorded"]
    raw["dsw"]["records"] = records
    assert not e2e.steps(raw)["exploration"]
    records.append({"kind": "object.committed", "object_kind": "data.look", "seq": 999})
    assert e2e.steps(raw)["exploration"]


def test_a_scripted_data_leg_published_by_its_stand_in_is_no_failure_of_agency():
    def unasked(model):
        def change(raw):
            raw["dsw"]["records"] = [r for r in raw["dsw"]["records"] if r not in ASKED]
            raw["dsw"]["meta"] = {**raw["dsw"]["meta"], "model": model}

        return change

    assert status(scored("e2e-01-good", unasked("fake")), "user_agency") == PASS
    assert status(scored("e2e-01-good", unasked("real")), "user_agency") == FAIL
