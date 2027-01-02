"""The literature survey code runs: what it finds, opens, reads and concludes, with a scripted
model and index."""

import dataclasses
from typing import Any

import pytest

from logos_data.record import MemoryRecord
from logos_question import studies, survey_record
from logos_question.literature import screening, survey
from logos_question.literature.models import Author, Paper, SearchReport, SourceRecord, SourceStats
from logos_question.literature.note import PaperFinding
from logos_question.objects import EvidenceFinding, Gap, Question, Survey

BY = "agent:reader"
TEXT = "We ran a trial in shops. Ripe labels raised sales by 13% (n = 40 shops). The end."


def paper(key: str, title: str, *, source: str = "openalex", **more: Any) -> Paper:
    return Paper(paper_id=key, title=title, year=2015, abstract=f"About {title}.",
                 oa_urls=(f"https://papers.example/{key}",),
                 source_records=(SourceRecord(source, key, ""),), **more)  # fmt: skip


NEAR = paper("near", "Ripe labels and fruit sales in forty shops", doi="10.1/near")
AGAINST = paper("against", "Stickers do not change what shoppers of peaches buy", doi="10.1/no")
GONE = paper("gone", "A withdrawn study of ripe labels", is_retracted=True)
OTHER = paper("other", "The history of fruit shops in the north")


def report(papers: list[Paper], queries: list[str]) -> SearchReport:
    return SearchReport(
        papers=papers, per_query={q: {"openalex": len(papers)} for q in queries},
        per_source={"openalex": SourceStats(papers=len(papers))},
        ranked={q: {"openalex": papers} for q in queries},
    )  # fmt: skip


async def _report(papers: list[Paper], queries: list[str]) -> SearchReport:
    return report(papers, queries)


class Index:
    def __init__(self) -> None:
        self.titled: list[str] = []

    async def search(self, queries, *, limit, year_min=0, sources=None):
        if limit == 4:  # one work looked up by its title
            self.titled += queries
            return report([p for p in (NEAR, AGAINST) if any(p.title == q for q in queries)],
                          list(queries))  # fmt: skip
        return report([NEAR, GONE, OTHER], list(queries))

    async def lookup(self, dois, *, only=None):
        return report([p for p in (NEAR, AGAINST) if p.doi in dois], list(dois))


def finding(quote: str, effect: str = "13% higher") -> PaperFinding:
    return PaperFinding(quote=quote, claim="Labels raise sales", direction="supports",
                        effect=effect, answers=["size"])  # fmt: skip


OPENING = survey.Opening(
    kind="context", known="Labels raise sales", rests_on=["F1", "F99"],
    open="Whether labels help when fruit is cheap", adds="Prices differ here", question="Do they?",
    columns=["price"], if_yes="use them", if_no="do not", repeats_the_question=False,
)  # fmt: skip


class Model:
    """Answers each kind of question; ``fails`` names the shapes it cannot answer."""

    def __init__(self, *, drop: bool = False, fails: tuple[str, ...] = ()) -> None:
        self.drop, self.fails, self.asked = drop, fails, []
        self.searched: list[str] = []

    async def __call__(self, prompt, shape, *, effort="low", web=False, outside=""):
        prompt = f"{prompt}\n{outside}"
        self.asked.append((shape.__name__, prompt))
        self.searched += [prompt] if web else []
        if shape.__name__ in self.fails:
            raise RuntimeError("no answer")
        return getattr(self, shape.__name__.lower())(prompt)

    def terms(self, prompt):
        return survey.Terms(question="Do ripe labels raise sales?", practice="labels",
                            names=["cue"], origin="", queries=["ripe label sales"])  # fmt: skip

    def seen(self, prompt):
        return survey.Seen(papers=[survey.Named(
            title="A trade report on stickers for ripe fruit", url="https://trade.example/r",
            found="13% more")])  # fmt: skip

    def marks(self, prompt):
        rows = [x for x in prompt.splitlines() if x[:1].isdigit()]
        return survey.Marks(papers=[survey.Mark(
            n=int(x.split(".")[0]), part="none" if "history" in x else "same",
            worth=1 if "history" in x else 9) for x in rows])  # fmt: skip

    def picks(self, prompt):
        rows = [x for x in prompt.splitlines() if x[:1].isdigit()]
        return survey.Picks(papers=[survey.Picked(n=int(x.split(".")[0]), why="w") for x in rows])

    def reading(self, prompt):
        return survey.Reading(is_it="the work itself", keep=True, reason="same comparison",
                              findings=[finding("Ripe labels raised sales by 13% (n = 40 shops)")])

    def skims(self, prompt):
        rows = [x for x in prompt.splitlines() if x[:1].isdigit()]
        return survey.Skims(papers=[survey.Skim(
            n=int(x.split(".")[0]), keep=True, reason="near",
            findings=[finding(f"About {x.partition('TITLE ')[2].rpartition(' (')[0]}", "9%")])
            for x in rows])  # fmt: skip

    def looks(self, prompt):
        return survey.Looks(looks=[])

    def weighed(self, prompt):
        return survey.Weighed(
            closest="F1", settled="Labels raise sales.", unsettled="By how much.",
            expected=survey.Expected(
                unit="units a week", left_out=[], against_what_matters="above it", trust="fair",
                why="trials", steps=[
                    survey.SizeStep(finding="F1", low="0.13*500", high="0.13*600", how="of mean"),
                    survey.SizeStep(finding="F1", low="0.4*500", high="0.4*500", how="invented"),
                    survey.SizeStep(finding="F1", low="0.13*500", high="40*500", how="the n"),
                    survey.SizeStep(finding="F1", low="0.13*730", high="0.13*730", how="whose?"),
                ]),
            openings=[OPENING],
        )  # fmt: skip

    def placed(self, prompt):
        steps = self.weighed(prompt).expected.steps
        return survey.Placed(steps=steps, left_out=[])

    def told(self, prompt):
        return survey.Told(against_what_matters="above it", trust="fair", why="trials")

    def attack(self, prompt):
        return survey.Attack(names_tried=["marketing"], verdict="partly answered", left="when dear",
                             against=[survey.Against(title=AGAINST.title, doi="10.1/no",
                                                     found="nothing ([a](https://a.org))",
                                                     weight="answers part")])

    def missing(self, prompt):
        return survey.Missing(papers=[])

    def rewritten(self, prompt):
        return survey.Rewritten(drop=self.drop, why="granted", opening=OPENING)


async def fetch(url: str) -> str | None:
    return f"{NEAR.title}\n{AGAINST.title}\n{TEXT}"


ABOUT = "They want to know if labels help. They sell 500 to 600 a week."


async def outcome(model: Model, index: Any = None) -> survey.Outcome:
    return await survey.run(model, index or Index(), fetch, ABOUT)


def written(out: survey.Outcome) -> tuple[MemoryRecord, Survey]:
    record = MemoryRecord()
    studies.write_protocol(record, include=[], by=BY, staged=True, queries=["ripe label sales"])
    ids = survey_record.log_searches(record, out.found.reports, by=BY, filters={})
    nearest = next((r for r in out.rows if out.weighed and r.key == out.weighed.closest), None)
    found, missed = survey_record.note_reads(record, out.reads, ids, by=BY, closest=nearest)
    made = survey_record.conclude(
        record, out, asked="Do labels help?", of=None, findings=found, missed=missed, by=BY,
    )  # fmt: skip
    return record, made


async def test_a_survey_opens_what_index_and_web_name_and_never_a_withdrawn_or_idle_paper():
    out = await outcome(Model())
    opened = {r.paper.title for r in out.reads}
    assert {NEAR.title, "A trade report on stickers for ripe fruit", AGAINST.title} == opened
    assert all(r.depth == "full_text" for r in out.reads)


async def test_what_a_survey_concludes_stands_on_findings_of_the_record():
    record, made = written(await outcome(Model()))
    findings = {f.id: f for f in record.items(EvidenceFinding)}
    assert made.closest in findings and "closest" in findings[made.closest].answers
    assert all(f.evidence_depth == "full_text" for f in findings.values())
    (gap,) = record.items(Gap)
    assert made.openings[0].gap == gap.id
    assert set(gap.justification.established_by) <= set(findings)  # F99 was cited, nobody wrote it
    assert "Stickers do not change" in made.openings[0].against[0]
    size = studies.expected(record)
    assert (size["low"], size["high"]) == pytest.approx((65, 78))
    # nothing starts from a number that is no effect, or takes one nobody gave
    # a study once put right is no more among the refused; two nobody spoke of are named
    assert [x.endswith("why it is left out") for x in size["left_out"]] == [True, True]
    # who chooses the question reads it in words, with where each study can be read
    said = studies.known_said(record)
    assert said["expect"] == "65 to 78 units a week" and said["settled"] == "Labels raise sales."
    assert said["could_also_ask"][0]["question"] == "Do they?" and "answered_already" not in said
    assert "https://doi.org/10.1/near" in {s["read_at"] for s in studies.closest(record)}


def shelf(count: int) -> list[Paper]:
    return [paper(f"p{n}", f"Ripe labels in the shops of town number {n}", doi=f"10.1/p{n}")
            for n in range(count)]  # fmt: skip


async def test_what_is_not_opened_is_read_by_its_abstract_and_opened_while_it_gives_sizes(
    monkeypatch,
):
    for name, value in {"OPENED": 2, "MORE": 5, "WAVE": 2, "SKIMMED_AT_ONCE": 3}.items():
        monkeypatch.setattr(survey, name, value)
    index = Index()
    index.search = lambda queries, **k: _report(shelf(10), list(queries))

    async def two_waves(url: str) -> str | None:  # the first four stand open, no other does
        n = next((n for n in range(4) if url.endswith(f"/p{n}")), None)
        return None if n is None else f"Ripe labels in the shops of town number {n}. {TEXT}"

    model = Model(fails=("Seen", "Weighed"))
    out = await survey.run(model, index, two_waves, "Do labels help?", web=False)
    assert len(out.reads) == 10 and all(r.reading for r in out.reads)
    assert [r.paper.paper_id for r in out.reads if r.depth == "full_text"] == [
        "p0", "p1", "p2", "p3"]  # fmt: skip
    # the second wave gave no size from a text: the last paper is not tried
    assert [name for name, _ in model.asked].count("Reading") == 6
    counts = written(out)[1].counts
    assert counts["opened"] == 10 and counts["read_by_abstract"] == 6


async def test_a_paper_the_person_holds_is_read_from_their_documents():
    async def walled(url: str) -> str | None:
        return f"{NEAR.title}\n{TEXT}" if url == "doc:1" else None

    class Sorts(Model):
        def documents(self, prompt):
            return survey.Documents(documents=[
                survey.Document(n=1, is_study=True, title=NEAR.title, year=2015, doi="10.1/told"),
                survey.Document(n=2, is_study=False, title="The rules of our shops"),
                survey.Document(n=3, is_study=True, title="Peaches nobody indexed", year=2020),
                survey.Document(n=4, is_study=True, title="A title it does not hold")])

    texts = {"doc:1": f"JOURNAL 7 (2)\nPublisher, all rights reserved\n{NEAR.title}\n{TEXT}",
             "doc:2": f"The rules of our shops. We follow: {NEAR.title}",
             "doc:3": f"Peaches nobody\nindexed. {TEXT}", "doc:4": "Something else."}  # fmt: skip

    async def held(url: str) -> str | None:
        return texts.get(url)

    own = await survey.own_papers(Sorts(), texts)
    assert [(p.oa_urls, p.doi) for p in own] == [(("doc:1",), ""), (("doc:3",), "")]
    # one the search met is that paper; one no index holds is read all the same, approved or not
    for admitted in (None, set()):
        found = await survey.search(Model(), Index(), Model().terms(""), web=False)
        out = await survey.run(Model(), Index(), held, ABOUT, web=False, own=own, found=found,
                               admitted=admitted)  # fmt: skip
        assert [(r.url, r.depth) for r in out.reads][:2] == [
            ("doc:1", "full_text"), ("doc:3", "full_text")]  # fmt: skip
        assert out.reads[0].paper.paper_id == NEAR.paper_id
    # one nobody holds is named to them, with where it is sold
    record, made = written(await survey.run(Model(), Index(), walled, ABOUT, web=False))
    assert "10.1/near" in made.closed[0]
    assert NEAR.title in studies.known_said(record)["you_could_add"]


async def test_an_abstract_one_index_lacks_is_looked_up_by_doi_in_the_next_before_judging():
    bare_, asked = dataclasses.replace(NEAR, abstract=""), []

    class Two(Index):
        async def lookup(self, dois, *, only=None):
            asked.append((tuple(only or ()), tuple(dois)))
            return report([NEAR] if "semantic_scholar" in (only or ()) else [], list(dois))

    index = Two()
    index.search = lambda queries, **k: _report([bare_], list(queries))
    model = Model(fails=("Seen", "Weighed"))
    out = await survey.run(model, index, fetch, "Do labels help?")
    assert asked == [(("europepmc",), (NEAR.doi,)), (("semantic_scholar",), (NEAR.doi,))]
    marked = next(said for shape, said in model.asked if shape == "Marks")
    assert NEAR.abstract in marked and out.reads[0].paper.abstract == NEAR.abstract
    asked.clear()
    await survey.run(model, index, fetch, "Do labels help?", sources=["openalex"])
    assert asked == []  # a source the person took out is not asked


def test_a_copy_names_its_work_and_a_work_of_others_is_none():
    mine = dataclasses.replace(NEAR, title="Default tips and the taxi screen",
                               authors=(Author(name="Kareem Haggag"),))  # fmt: skip
    assert survey.is_copy(mine, "Default Tips. Haggag, K. and Paci, G. Working paper")
    assert survey.is_copy(mine, "DEFAULT TIPS AND THE TAXI SCREEN\nAbstract")
    assert not survey.is_copy(mine, "Tips in restaurants, by Lynn. Abstract")
    assert not survey.is_copy(mine, "Haggag, K. Free trials and attention")
    short = dataclasses.replace(NEAR, title="Nhạc ở xưởng may và năng suất", authors=())
    assert survey.is_copy(short, "NHẠC Ở XƯỞNG MAY VÀ NĂNG SUẤT lao động")
    assert not survey.is_copy(short, "Tiền công ở xưởng da")


async def test_a_named_paper_is_looked_for_in_the_free_indexes_before_the_metered_one():
    asked = []

    class Metered(Index):
        async def search(self, queries, *, limit, year_min=0, sources=None):
            asked.append((sorted(next(iter(sources.values()))), sorted(queries)))
            free = "crossref" in next(iter(sources.values()))
            return report([p for p in ((NEAR,) if free else (AGAINST,)) if p.title in queries],
                          list(queries))  # fmt: skip

        async def lookup(self, dois, *, only=None):
            asked.append((sorted(only), list(dois)))
            return report([dataclasses.replace(NEAR, oa_urls=("https://open.example/n",))], [])

    found = survey.Found(Model().terms(""))
    named = [survey.Named(title=p.title, url="", found="x") for p in (NEAR, AGAINST)]
    ids = await survey.take_named(Metered(), found, named)
    assert len(ids) == 2 and "https://open.example/n" in found.papers[NEAR.paper_id].oa_urls
    assert asked == [(["crossref", "europepmc"], sorted([NEAR.title, AGAINST.title])),
                     (["openalex"], [AGAINST.title]), (["openalex"], [NEAR.doi])]  # fmt: skip


async def test_the_spare_index_is_asked_when_the_widest_one_is_silent():
    class Spent(Index):
        async def search(self, queries, *, limit, year_min=0, sources=None):
            self.titled.append(sorted(next(iter(sources.values()))))
            made = report([NEAR], list(queries))
            made.per_source = {"openalex": SourceStats(), "europepmc": SourceStats(papers=1)}
            return made

    index = Spent()
    await survey.search(Model(fails=("Seen", "Marks")), index, Model().terms(""))
    assert index.titled[1] == ["crossref"]


async def test_a_work_behind_a_wall_is_read_whole_where_an_open_copy_is_found():
    class Finds(Model):
        def copies(self, prompt):
            assert NEAR.title in prompt
            return survey.Copies(copies=[survey.Copy(n=1, url="https://author.example/near.pdf"),
                                         survey.Copy(n=9, url="https://no.example/x")])

    async def walled(url: str) -> str | None:
        return f"{NEAR.title}\n{TEXT}" if "author.example" in url else None

    index = Index()
    index.search = lambda queries, **k: _report([NEAR], list(queries))
    out = await survey.run(Finds(fails=("Seen", "Weighed")), index, walled, "Do labels help?")
    (made,) = out.reads
    assert (made.depth, made.url) == ("full_text", "https://author.example/near.pdf")
    out = await survey.run(Finds(fails=("Seen", "Weighed")), index, walled, "x", web=False)
    assert out.reads[0].depth == "abstract"  # without the web nobody looks for one


async def test_a_page_about_a_paper_is_not_the_paper_read():
    class About(Model):
        def reading(self, prompt):
            made, page = super().reading(prompt), "WHAT ITS ADDRESS GAVE" in prompt
            said = "About Ripe labels and fruit sales in forty shops."
            return made if page and "trade" in prompt.lower() else made.model_copy(update={
                "is_it": "a page about it" if page else "its abstract",
                "findings": [] if page else [finding(said)]})  # fmt: skip

    out = await survey.run(About(fails=("Weighed",)), Index(), fetch, "Do labels help?")
    depth = {r.paper.title: r.depth for r in out.reads}
    assert depth == {NEAR.title: "abstract",
                     "A trade report on stickers for ripe fruit": "full_text"}  # fmt: skip


async def test_without_the_web_only_the_indexes_are_asked_and_an_idea_is_said_to_be_untested():
    model = Model()
    out = await survey.run(model, Index(), fetch, "Do labels help?", web=False)
    assert not {"Seen", "Attack"} & {name for name, _ in model.asked}
    assert [r.paper.title for r in out.reads] == [NEAR.title]
    assert "nobody could look" in written(out)[1].openings[0].why


class Answered(Model):
    """Somebody says the idea is answered, by a study of ``title``."""

    title = AGAINST.title

    def attack(self, prompt):
        return survey.Attack(names_tried=["marketing"], verdict="answered already", left="",
                             against=[survey.Against(title=self.title, weight="answers it")])


async def test_every_study_that_measured_a_size_is_used_or_left_out_with_why(monkeypatch):
    monkeypatch.setattr(survey, "PLACED_AT_ONCE", 1)

    class Judges(Model):
        def placed(self, prompt):
            if "[F2]" not in prompt:
                return survey.Placed(steps=[], left_out=[
                    survey.LeftOut(finding=f"F{n}", why="reminders") for n in range(1, 9)])
            return survey.Placed(left_out=[], steps=[
                survey.SizeStep(finding="F2", low="0.13*500", high="0.13*500", how="of mean")])

        def told(self, prompt):
            assert "65 to 78" in prompt and "65 to 65" in prompt  # as code computed them
            return survey.Told(against_what_matters="near it", trust="weak", why="two trials")

    model = Judges()
    made = written(await outcome(model))[1]
    assert [s.low for s in made.sizes] == [65, 65] and made.trust_why == "two trials"
    assert not any("nobody said" in x for x in made.left_out)
    assert any("reminders" in x for x in made.left_out)
    made = written(await outcome(Model(fails=("Placed", "Told"))))[1]
    assert made.sizes and any("nobody said why" in x for x in made.left_out)
    assert not made.against_what_matters  # the words for the first list are not kept


async def test_a_study_counts_once_in_the_size_to_expect():
    out = await outcome(Model())
    first = survey.SizeStep(finding="F1", low="0.13*500", high="0.13*500", how="of mean")
    second = first.model_copy(update={"low": "0.13*600", "high": "0.13*600", "how": "a subgroup"})
    given = out.weighed.expected.model_copy(update={"steps": [first, second]})
    kept, refused = survey.sizes(given, out.rows, ABOUT)
    assert [(s.low, s.high) for s in kept] == [(65, 65)] and not refused


@pytest.mark.parametrize("sum_, held", [
    ("0.13*500", True), ("0.13*12*500", True), ("(1-0.13)*500", True),
    ("0.03*500", False),  # its p-value
    ("0.13*2024", False),  # a year of the brief
    ("0.13-0.13+365", False),  # a number that only changes units
])  # fmt: skip
async def test_a_size_is_made_of_the_effect_and_the_file_and_of_nothing_else(sum_, held):
    out = await outcome(Model())
    row = out.rows[0]
    told = row.finding.model_copy(update={"uncertainty": "p = 0.03"})
    text = f"{row.read.text} p = 0.03"
    row = dataclasses.replace(row, finding=told, read=dataclasses.replace(row.read, text=text))
    step = survey.SizeStep(finding=row.key, low=sum_, high=sum_, how="x")
    given = out.weighed.expected.model_copy(update={"steps": [step]})
    kept, _ = survey.sizes(given, [row], f"{ABOUT} The cohort of 2024.")
    assert bool(kept) is held


async def test_a_size_a_second_reader_reads_the_other_way_round_is_not_kept():
    class Second(Model):
        def looks(self, prompt):
            assert "65" not in prompt and "PASSAGE" in prompt  # nor told what was computed
            return survey.Looks(looks=[survey.Look(finding="F1", says="less", its_size=True)])

    out = await outcome(Model())
    given = out.weighed.expected.model_copy(update={
        "steps": out.weighed.expected.steps[:1], "above_zero": "more sales with labels"})
    weighed = out.weighed.model_copy(update={"expected": given})

    class Same(Model):
        def placed(self, prompt):
            assert "the other way round" in prompt
            return survey.Placed(steps=given.steps, left_out=[])

    _, kept, refused = await survey.sized(
        Same(), ABOUT, out.found.terms, weighed, out.rows, second=Second())
    assert not kept and any("the other way round" in why for _, why in refused)


async def test_two_reports_of_one_trial_count_once():
    out = await outcome(Model())
    first, other = out.rows[0], next(r for r in out.rows if r.read is not out.rows[0].read)
    steps = [survey.SizeStep(finding=r.key, low="0.13*500", high="0.13*500", how="x")
             for r in (first, other)]  # fmt: skip
    given = out.weighed.expected.model_copy(update={"steps": steps})
    assert len(survey.sizes(given, out.rows, ABOUT)[0]) == 2
    given = given.model_copy(update={"one_trial": [[first.key, other.key]]})
    kept, left = survey.sizes(given, out.rows, ABOUT)
    assert len(kept) == 1 and left[0][1].startswith(survey.SAME_PEOPLE)


async def test_a_retraction_a_second_index_tells_of_takes_the_paper_out():
    class Late(Index):
        async def lookup(self, dois, *, only=None):
            gone = dataclasses.replace(NEAR, abstract="", is_retracted=True)
            return report([gone] if only == ("europepmc",) else [], list(dois))

    index = Late()
    index.search = lambda queries, **k: _report([dataclasses.replace(NEAR, abstract="")],
                                                list(queries))  # fmt: skip
    out = await survey.run(Model(), index, fetch, ABOUT, web=False)
    assert not out.reads and out.found.papers["near"].is_retracted


async def test_an_opening_half_said_costs_only_itself():
    class Half(Model):
        def rewritten(self, prompt):
            made = super().rewritten(prompt)
            return made.model_copy(update={"opening": made.opening.model_copy(
                update={"known": ""})})  # fmt: skip

    record, made = written(await outcome(Half()))
    assert list(record.items(EvidenceFinding)) and made.openings[0].status == "unfinished"


async def test_a_paper_somebody_keeps_is_not_put_out_by_a_reading_that_quotes_nothing():
    record, _ = written(await outcome(Model()))
    kept = studies.papers_kept(record)
    out = await outcome(Model())
    nothing = [dataclasses.replace(r, reading=r.reading.model_copy(update={"keep": False}))
               for r in out.reads]  # fmt: skip
    _, missed = survey_record.note_reads(record, nothing, {}, by=BY)
    assert kept and studies.papers_kept(record) == kept and len(missed) >= len(kept)


async def test_papers_nobody_could_read_are_no_absence_of_evidence():
    out = await outcome(Model(fails=("Reading",)))
    out.reads = [dataclasses.replace(paper_, reading=None) for paper_ in (
        survey.Read(NEAR, "abstract", ""),)]  # fmt: skip
    record, made = written(out)
    assert studies.looked_for(record) == {} and any("could be read" in x for x in made.limits)


async def test_a_question_is_shown_the_survey_of_its_own_outcome():
    record, made = written(await outcome(Model()))
    wages, grades = (Question(text="Do labels help?", source="researcher", kind="explain",
                              family="associate", why_it_matters="x", done_when="x",
                              ceiling="association", proposed_by=BY,
                              targets={"x": ["work"], "y": [y]})
                     for y in ("wage", "grade"))  # fmt: skip
    record.append(made.model_copy(update={"id": "survey-w", "outcome": ["wage"],
                                          "compared": ["work"]}))  # fmt: skip
    assert studies.survey_of(record, wages).id == "survey-w"
    assert (studies.survey_of(record, grades) or made).id != "survey-w"


async def test_a_study_that_measured_a_size_is_not_passed_over_in_silence():
    out = await outcome(Model())
    none = out.weighed.expected.model_copy(update={"steps": [], "left_out": []})
    silent = survey.unsaid(none, out.rows)
    assert len(silent) == len({r.read.paper.paper_id for r in out.rows}) == 3
    left = [survey.LeftOut(finding=silent[0], why="another cause")]
    assert survey.unsaid(none.model_copy(update={"left_out": left}), out.rows) == silent[1:]


async def test_an_idea_is_answered_only_by_a_study_that_was_read():
    record, made = written(await outcome(Answered(drop=True)))
    assert not list(record.items(Gap)) and made.openings[0].status == "answered"
    assert AGAINST.title in studies.known_said(record)["answered_already"][0]
    # one nobody finds settles nothing: the idea goes on to be written again
    Answered.title = "A study that somebody only remembers of ripe labels"
    record, made = written(await outcome(Answered()))
    assert made.openings[0].status == "stands" and list(record.items(Gap))
    # one given up is not told as answered
    record, made = written(await outcome(Model(drop=True)))
    assert made.openings[0].status == "dropped" and "granted" in studies.scoped(record).reason
    assert "answered_already" not in studies.known_said(record)


async def test_no_search_of_the_web_is_given_a_name_a_number_or_a_document_of_the_brief():
    class Named(Model):
        def terms(self, prompt):
            return super().terms(prompt).model_copy(update={
                "private": ["Fruit & Co", "Mai Tran"],
                "practice": "labels at Fruit & Co (mai@fruit.example)",
                "queries": ["Fruit & Co", "ripe label sales Mai Tran"]})  # fmt: skip

    model = Named()
    out = await survey.run(model, Index(), fetch, "Mai Tran of Fruit & Co sold 7315 with labels.")
    said = "\n".join(model.searched)
    assert model.searched and not any(x in said for x in ("Fruit & Co", "Mai", "7315", "@"))
    assert out.found.terms.queries == ["ripe label sales"]


async def test_a_name_the_model_forgets_to_tell_is_kept_back_all_the_same():
    class Forgets(Model):
        def terms(self, prompt):
            return super().terms(prompt).model_copy(update={
                "origin": "the Big Basket survey",
                "queries": ["ripe label sales Binh Minh Market", "Big Basket survey labels"]})

    model = Forgets()
    out = await survey.run(model, Index(), fetch, "At Binh Minh Market and in Big Basket survey.")
    assert out.found.terms.queries == ["ripe label sales", "Big Basket survey labels"]
    assert not any("Binh Minh" in prompt for prompt in model.searched)


async def test_the_range_is_told_with_what_changed_since_it_was_worked_out():
    record, made = written(await outcome(Model()))
    later = made.model_copy(update={
        "id": "survey-later", "against_what_matters": "More than you need.",
        "mattered": {"amount": 3.0, "unit": "sales"}, "data": "v1"})  # fmt: skip
    record.append(later)
    said = studies.known_said(record, None, {"amount": 3, "unit": "sales a week"})
    assert said["beside_what_matters"] == "More than you need."
    assert "data changed" in said["how_far_to_trust"]
    said = studies.known_said(record, None, {"amount": 90, "unit": "sales a week"})
    assert "90 sales a week" in said["beside_what_matters"]
    record.append(later.model_copy(update={"id": "survey-old", "mattered": None}))
    said = studies.known_said(record, None, {"amount": 90, "unit": "sales a week"})
    assert said["beside_what_matters"] == "More than you need."  # nobody can tell what stood then


async def test_a_referee_sees_nothing_of_the_review_and_what_it_names_is_read():
    class Lacks(Model):
        def attack(self, prompt):
            return super().attack(prompt).model_copy(update={"against": []})

        def missing(self, prompt):
            return survey.Missing(papers=[survey.Named(title=AGAINST.title, doi="10.1/no")])

    model, second = Lacks(), Lacks(fails=("Missing",))
    out = await survey.run(model, Index(), fetch, ABOUT, second=second)
    blind = next(prompt for name, prompt in second.asked if name == "Missing")
    assert NEAR.title not in blind and "Labels raise sales" not in blind
    assert (out.apart, out.held) == (1, 0)  # the reviewer's model had no web: the first looked
    assert AGAINST.title in {r.paper.title for r in out.reads}
    assert AGAINST.title in [prompt for name, prompt in model.asked if name == "Weighed"][-1]


def test_a_survey_speaks_for_a_question_of_the_same_outcome_and_comparison():
    def asks(text, outcome):
        return Question(text=text, source="agent", kind="explain", family="effect",
                        targets={"outcome": [outcome], "exposure": ["label"]}, ceiling="explore",
                        proposed_by=BY)  # fmt: skip

    made = Survey(asked="Do labels help?", question="q", outcome=["sales"], compared=["label"],
                  by=BY)  # fmt: skip
    assert studies.speaks_for(made, asks("Do ripe labels raise sales?", "sales"))
    assert not studies.speaks_for(made, asks("Do labels change waste?", "waste"))


@pytest.mark.parametrize(("quote", "held"), [
    ("The label was effective in both groups of forty shops", False),
    ("The label was not effective in both groups of forty shops", True),
    ("The label was not effective in both groups of shops", True),
    ("The label was not effective in both groups of forty stores", False),
])  # fmt: skip
def test_a_quote_is_put_right_only_where_it_says_the_same(quote, held):
    text = "Trial. The label was not effective in both groups of forty shops. The end."
    assert (survey.as_written(quote, text) is not None) is held


def test_two_works_of_one_title_are_two():
    out = survey.Found(Model().terms(""))
    one = paper("a", "An experiment", doi="10.1/a")
    survey.gather(out, [one, paper("b", "An experiment", doi="10.1/b"),
                        dataclasses.replace(paper("c", "An experiment"), year=1990),
                        paper("d", "An experiment")])  # fmt: skip
    assert list(out.papers) == ["a", "b", "c"]


async def test_a_source_that_gave_only_errors_is_not_said_to_be_searched():
    class Down(Index):
        async def search(self, queries, *, limit, year_min=0, sources=None):
            made = report([], list(queries))
            made.per_source = {"openalex": SourceStats(errors=["HTTP 429"])}
            return made

    out = await survey.run(Model(), Down(), fetch, ABOUT, web=False)
    record, made = written(out)
    assert studies.looked_for(record) == {} and studies.scoped(record) is None
    assert any("no answer from openalex" in x for x in made.limits)


async def test_of_many_studies_the_middle_one_is_told_beside_the_ends():
    record, made = written(await outcome(Model()))
    one = made.sizes[0]
    ends = [one.model_copy(update={"low": x, "high": x}) for x in (1.0, 2.0, 3.0, 9.0, 40.0)]
    record.append(made.model_copy(update={"id": "survey-many", "sizes": ends}))
    said = studies.known_said(record)["expect"]
    assert said.startswith("1 to 40") and said.endswith("the middle one of 5 studies is about 3")


async def test_a_paper_set_aside_later_takes_its_size_with_it():
    record, made = written(await outcome(Model()))
    assert studies.survey_of(record).id == made.id and studies.expected(record)
    held = {f.id: f.card for f in record.items(EvidenceFinding)}
    paper_id = next(c.paper for c in studies.current_cards(record)
                    if c.id == held[made.sizes[0].finding])  # fmt: skip
    done = screening.batch(record, round_name="full_text", by="person", items=[
        {"paper_id": paper_id, "outcome": "exclude", "reason": "another product"}])  # fmt: skip
    assert not done["refused"] and studies.expected(record) is None
    # and a survey that ends after somebody set a paper aside leaves it so
    out = await outcome(Model())
    _, missed = survey_record.note_reads(record, out.reads, {}, by=BY)
    assert any("set aside meanwhile" in m for m in missed)


@pytest.mark.parametrize("fails", [("Seen",), ("Picks",), ("Marks", "Picks"), ("Weighed",),
                                   ("Attack",), ("Rewritten",), ("Reading",)])  # fmt: skip
async def test_a_step_that_gives_nothing_is_said_and_costs_only_itself(fails):
    out = await outcome(Model(fails=fails))
    record, made = written(out)
    assert made.limits or made.openings[0].status in ("untested", "unfinished")
    if fails[0] in ("Seen", "Picks", "Weighed", "Attack", "Rewritten"):
        assert list(record.items(EvidenceFinding))


def test_only_plain_arithmetic_is_computed():
    assert survey.computed("0.05 * (500 + 40)") == pytest.approx(27)
    for wrong in ("__import__('os')", "2**9", "1/0", "x*2", "", "0.1*"):
        assert survey.computed(wrong) is None
