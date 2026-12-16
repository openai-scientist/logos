import httpx
import pytest

from management.core.errors import APIError
from management.explore import paper_comparison as retrieval


def chunk(file, name, text, heading="Methods"):
    return {"file_id": file, "chunk_id": name, "content": text, "headings": [heading]}


@pytest.mark.asyncio
async def test_per_paper_coverage_and_targeted_retry():
    calls = []

    def respond(request):
        import json

        body = json.loads(request.content)
        file = body["file_ids"][0]
        calls.append(body)
        found = [chunk(file, file + "-method", "The architecture uses attention.")]
        if len([c for c in calls if c["file_ids"] == [file]]) > 1:
            found.append(
                chunk(file, file + "-result", "The experiment results improve accuracy.", "Results")
            )
        return httpx.Response(200, json={"items": found})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://papers"
    ) as client:
        items, budget = await retrieval.retrieve(
            client, "project", ["a", "b"], "Compare architecture and results", True
        )
    assert budget == 16 and len(calls) == 4
    assert all(
        any(c["file_id"] == file and "results" in c["content"] for c in items)
        for file in ("a", "b")
    )


@pytest.mark.asyncio
async def test_vietnamese_followup_and_profile_are_search_hints():
    import json

    calls = []

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        return httpx.Response(200, json={"items": [chunk("a", "1", "The method uses attention.")]})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://papers"
    ) as client:
        items, _ = await retrieval.retrieve(
            client,
            "project",
            ["a"],
            "Giả định của nó là gì?",
            False,
            context="Previous question: attention",
            profiles={"a": {"keywords": ["transformer"]}},
        )
    assert len(calls) == 2
    assert "Context: attention" in calls[0]["question"]
    assert "assumptions" in calls[1]["question"] and "transformer" in calls[1]["question"]
    assert items[0]["content"] == "The method uses attention."


@pytest.mark.asyncio
async def test_rejects_cross_file_and_excess_sources():
    def respond(request):
        return httpx.Response(200, json={"items": [chunk("other", "1", "text")]})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://papers"
    ) as client:
        with pytest.raises(APIError, match="index changed"):
            await retrieval.retrieve(client, "project", ["a"], "question", False)
        with pytest.raises(APIError, match="at most 24"):
            await retrieval.retrieve(
                client, "project", list(map(str, range(25))), "question", False
            )


def test_narrow_results_prefer_relevant_chunks_over_references():
    chunks = [
        chunk("a", "ref", "results experiment", "References"),
        chunk("a", "method", "method architecture"),
        chunk("a", "results", "results experiment", "Results"),
    ]
    selected = retrieval._ranked(chunks, ["results"], 1, False)
    assert selected[0]["chunk_id"] == "results"


def test_assumptions_are_not_limitations_or_unrelated_mentions():
    assert retrieval._dimensions("What assumptions does the method make?") == [
        "method",
        "assumptions",
    ]
    assumption = chunk("a", "1", "We assume access to a parallel corpus.")
    limitation = chunk("a", "2", "One limitation is the high computational cost.")
    assert retrieval._coverage(assumption, "assumptions")
    assert not retrieval._coverage(assumption, "limitations")
    assert retrieval._coverage(limitation, "limitations")
    assert not retrieval._coverage(limitation, "assumptions")


def test_graph_contradictions_and_methodology_are_distinct():
    assert "method" in retrieval._dimensions("Create a methodology table")
    assert "contradictions" in retrieval._dimensions("Find conflicting findings")
    assert "concepts" in retrieval._dimensions("Lập sơ đồ tri thức")
    assert "concepts" in retrieval._dimensions("Create a knowledge graph")
    model = chunk("a", "1", "Our model was evaluated on a dataset.")
    relation = chunk("a", "2", "The encoder is based on self-attention.")
    assert not retrieval._coverage(model, "concepts")
    assert retrieval._coverage(relation, "concepts")


@pytest.mark.parametrize(
    "question", ["Còn bài thứ hai thì sao?", "What about the second paper?", "And the second one?"]
)
def test_ordinal_follows_current_source_order(question):
    assert retrieval.resolve_sources(question, ["b", "a"]) == ["a"]
    with pytest.raises(APIError, match="clarify"):
        retrieval.resolve_sources(question, ["a"])


def test_reference_and_duplicate_chunks_are_deprioritized():
    refs = chunk("a", "ref", "The method uses a transformer.", "References")
    method = chunk("a", "method", "The method uses a transformer.", "3 Methods")
    extra = chunk("a", "extra", "Different method with self attention.", "3 Methods")
    ranked = retrieval._ranked([refs, method, extra], ["method"], 3, False, "method")
    assert ranked[0]["chunk_id"] != "ref"
    # Identical reference text must not hide a non-reference excerpt.
    assert any(c["chunk_id"] == "method" for c in ranked)


@pytest.mark.asyncio
async def test_noncomparison_multi_paper_and_ordinal_search_scope():
    import json

    calls = []

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        file = body["file_ids"][0]
        return httpx.Response(
            200, json={"items": [chunk(file, file, "The method is based on attention.")]}
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://papers"
    ) as client:
        items, _ = await retrieval.retrieve(client, "p", ["a", "b"], "Summarize the method", False)
        assert {c["file_id"] for c in items} == {"a", "b"}
        calls.clear()
        items, _ = await retrieval.retrieve(
            client,
            "p",
            ["a", "b"],
            "Còn bài thứ hai thì sao?",
            False,
            context="Previous question: What method was used?\nPrevious answer: [1]",
        )
    assert {c["file_id"] for c in items} == {"b"}
    assert all(call["file_ids"] == ["b"] for call in calls)
    assert all("Previous answer" not in call["question"] for call in calls)


def test_assuming_an_example_is_not_a_method_assumption():
    example = chunk("a", "1", "Assuming the sentence is my dog is hairy, mask the fourth token.")
    assert not retrieval._coverage(example, "assumptions")


@pytest.mark.asyncio
async def test_ordinal_followup_uses_previous_question_dimensions():
    import json

    calls = []

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        return httpx.Response(
            200, json={"items": [chunk("b", "1", "There is no explicit prerequisite.")]}
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://papers"
    ) as client:
        await retrieval.retrieve(
            client,
            "p",
            ["a", "b"],
            "What about the second paper?",
            False,
            context=(
                "Previous question: What assumptions does the method make?\nPrevious answer: [1]"
            ),
        )
    assert len(calls) == 2
    assert all(call["file_ids"] == ["b"] for call in calls)
    assert "assumptions" in calls[1]["question"]


@pytest.mark.asyncio
async def test_fair_budget_never_silently_discards_papers():
    import json

    def respond(request):
        file = json.loads(request.content)["file_ids"][0]
        return httpx.Response(
            200, json={"items": [chunk(file, file, "An abstract about this work.")]}
        )

    files = [str(i) for i in range(24)]
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://papers"
    ) as client:
        items, budget = await retrieval.retrieve(client, "p", files, "Give an overview", False)
    assert budget == 24
    assert {c["file_id"] for c in items} == set(files)


def test_plural_ordinal_comparison_keeps_both_sources():
    assert retrieval.resolve_sources("Compare the first and second papers", ["a", "b"]) == [
        "a",
        "b",
    ]
    assert retrieval.resolve_sources("So sánh bài thứ nhất và thứ hai", ["a", "b"]) == ["a", "b"]


@pytest.mark.asyncio
async def test_methodology_preserves_primary_method_and_interleaves_papers():
    import json

    def respond(request):
        file = json.loads(request.content)["file_ids"][0]
        items = [
            chunk(file, file + str(i), f"The benchmark method accuracy {i}.", "Model Variations")
            for i in range(8)
        ]
        items.append(
            chunk(
                file,
                file + "primary",
                "Our model architecture uses encoder and decoder.",
                "3 Model Architecture",
            )
        )
        return httpx.Response(200, json={"items": items})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://papers"
    ) as client:
        for question in ("Lập bảng methodology của hai paper", "Create a methodology table"):
            items, _ = await retrieval.retrieve(client, "p", ["b", "a"], question, False)
            assert [c["file_id"] for c in items[:6]] == ["b", "a", "b", "a", "b", "a"]
            assert [c["chunk_id"] for c in items[:2]] == ["bprimary", "aprimary"]


def test_limitation_prefers_direct_downside_over_competing_keyword():
    candidates = [
        chunk(
            "a",
            "old",
            "A limitation of previous models is unidirectional training.",
            "Introduction",
        ),
        chunk("a", "actual", "A downside is a mismatch between training and inference.", "Method"),
    ]
    assert retrieval._coverage(candidates[1], "limitations")
    assert retrieval._ranked(candidates, ["limitations"], 1, False)[0]["chunk_id"] == "actual"


def test_broad_comparison_reserves_abstract_without_affecting_narrow_query():
    primary = chunk("a", "primary", "Our model architecture uses an encoder.", "Model architecture")
    abstract = chunk("a", "abstract", "Our experiments report 92 percent.", "Abstract")
    noisy = [
        chunk("a", str(i), f"Results method comparison experiment {i}", "Experiments")
        for i in range(8)
    ]
    candidates = [primary, *noisy, abstract]
    broad = retrieval._ranked(candidates, ["method", "results"], 3, False, broad=True)
    narrow = retrieval._ranked(candidates, ["method"], 1, False)
    assert [c["chunk_id"] for c in broad[:2]] == ["primary", "abstract"]
    assert [c["chunk_id"] for c in narrow] == ["primary"]


@pytest.mark.asyncio
async def test_broad_comparison_limitations_search_keeps_abstract_and_architecture():
    import json

    queries = []

    def respond(request):
        body = json.loads(request.content)
        file = body["file_ids"][0]
        queries.append(body["question"])
        if body["question"] == retrieval._OVERVIEW:
            items = [
                chunk(
                    file,
                    file + "primary",
                    "Our model architecture uses a network.",
                    "Model Architecture",
                ),
                chunk(
                    file, file + "abstract", "Our main results improved by 10 percent.", "Abstract"
                ),
            ]
        else:
            items = [
                chunk(file, file + str(i), f"ablation limitations results {i}", "Ablation")
                for i in range(10)
            ]
        return httpx.Response(200, json={"items": items})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://papers"
    ) as client:
        for files in (["a", "b"], ["b", "a"]):
            items, budget = await retrieval.retrieve(
                client,
                "p",
                files,
                "Compare objective, architecture, methodology, results, limitations and ablations",
                True,
                context="",
                profiles={file: {"keywords": ["hint"]} for file in files},
            )
            assert budget == 16
            assert [c["chunk_id"] for c in items[:4]] == [
                files[0] + "primary",
                files[1] + "primary",
                files[0] + "abstract",
                files[1] + "abstract",
            ]
    assert queries.count(retrieval._OVERVIEW) == 4


@pytest.mark.asyncio
async def test_broad_limitations_targeted_retry_fills_missing_direct_evidence():
    import json

    calls = []

    def respond(request):
        body = json.loads(request.content)
        file = body["file_ids"][0]
        query = body["question"]
        calls.append((file, query))
        if query == retrieval._OVERVIEW:
            items = [
                chunk(
                    file,
                    file + "architecture",
                    "Our model architecture uses layers.",
                    "Model Architecture",
                ),
                chunk(file, file + "abstract", "Our results improve accuracy.", "Abstract"),
            ]
        elif query == retrieval._LIMITATION_QUERY:
            items = [
                chunk(
                    file,
                    file + "limit",
                    "A downside is a mismatch between training and testing.",
                    "Method",
                )
            ]
        else:
            items = [
                chunk(
                    file,
                    file + "generic",
                    "A limitation is mentioned in previous work.",
                    "Introduction",
                )
            ]
        return httpx.Response(200, json={"items": items})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://papers"
    ) as client:
        items, budget = await retrieval.retrieve(
            client,
            "p",
            ["a", "b"],
            "Compare objectives, methodology, results and limitations",
            True,
        )
    assert budget == 16
    assert [c["chunk_id"] for c in items[:6]] == [
        "aarchitecture",
        "barchitecture",
        "aabstract",
        "babstract",
        "alimit",
        "blimit",
    ]
    assert sum(q == retrieval._LIMITATION_QUERY for _, q in calls) == 2
    assert len(calls) == 6
