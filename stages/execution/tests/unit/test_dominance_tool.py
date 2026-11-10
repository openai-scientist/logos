"""The dominance tools: exploration rows only, after the unseal, kept as an exploratory post hoc
entry that is never judged, and a proposal that states no cause."""

import pytest
from logos_tables.split import EXPLORATION

from logos_execution.report.dominance import CAUSAL_WORDS
from logos_execution.workspace import held, put
from tests.support import world

BLOCKS = {"design": ["group", "site"], "person": ["age"], "noise": ["w"]}
SEALED = "results are sealed until request_unseal succeeds"


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("dominance"))


@pytest.fixture
def sealed(w):
    return world.prepared(w)


@pytest.fixture
def unsealed(w):
    ctx, ws = world.prepared(w)
    assert world.call(ctx, ws, "request_unseal")["ok"]
    return ctx, ws


def run(ctx, ws, **more):
    return world.call(ctx, ws, "dominance", hypothesis_id="H1", blocks=BLOCKS, **more)


def test_it_is_refused_while_sealed_and_runs_after_the_unseal(sealed, unsealed):
    ctx, ws = sealed
    assert run(ctx, ws) == {"error": SEALED}
    assert world.call(ctx, ws, "propose_dominance", experiment_id="dominance-1", statement="x") == {
        "error": SEALED
    }
    ctx, ws = unsealed
    done = run(ctx, ws)
    assert done["ok"] and done["role"] == "exploratory" and done["label"].endswith("post hoc")
    assert [b["name"] for b in done["result"]["blocks"]] == list(BLOCKS)
    assert done["result"]["r2"] > 0


def test_it_reads_the_exploration_rows_only_and_is_never_judged(unsealed):
    ctx, ws = unsealed
    verdicts = len(ws.get("verdicts"))
    done = run(ctx, ws)
    data = held(ctx, ws)
    assert done["rows"] == "exploration"
    assert done["result"]["n_rows"] == int((data.labels == EXPLORATION).sum())
    assert (data.labels != EXPLORATION).any()  # positive control: other parts exist
    assert len(ws.get("verdicts")) == verdicts
    assert [e["experiment_id"] for e in ws.get("post_hoc")] == [done["experiment_id"]]


@pytest.mark.parametrize(
    ("blocks", "message"),
    [
        ({"a": ["group"]}, "between 2 and 8"),
        ({f"b{i}": ["age"] for i in range(9)}, "between 2 and 8"),
        ({"a": ["group"], "b": []}, "at least one column"),
        ({"a": ["group"], "b": ["y"]}, "outcome y is in a block"),
        ({"a": ["group"], "b": ["nope"]}, "does not describe the column nope"),
    ],
)
def test_a_bad_block_set_is_refused(unsealed, blocks, message):
    ctx, ws = unsealed
    refused = world.call(ctx, ws, "dominance", hypothesis_id="H1", blocks=blocks)
    assert message in refused["error"] and not ws.get("post_hoc")


def test_an_unknown_hypothesis_is_refused(unsealed):
    ctx, ws = unsealed
    refused = world.call(ctx, ws, "dominance", hypothesis_id="H9", blocks=BLOCKS)
    assert "not a hypothesis of the plan" in refused["error"]


def propose(ctx, ws, statement, experiment_id="dominance-1"):
    return world.call(
        ctx, ws, "propose_dominance", experiment_id=experiment_id, statement=statement
    )


def test_a_proposal_that_names_the_top_block_and_states_no_cause_is_kept(unsealed):
    ctx, ws = unsealed
    top = max(run(ctx, ws)["result"]["blocks"], key=lambda b: b["weight"])["name"]
    assert propose(ctx, ws, f"A later study could test whether {top} matters for y.") == {
        "ok": True,
        "proposal": f"A later study could test whether {top} matters for y.",
    }
    (entry,) = ws.get("post_hoc")
    assert entry["proposal"].startswith("A later study") and entry["role"] == "exploratory"
    assert "has its proposal already" in propose(ctx, ws, f"{top} again")["error"]


@pytest.mark.parametrize(
    "statement",
    [
        "design drives y, so a later study should test it.",
        "A later study should test whether design affects y.",
        "design leads to higher y.",
        "design is the cause.",
    ],
)
def test_a_causal_word_in_the_proposal_is_refused(unsealed, statement):
    ctx, ws = unsealed
    run(ctx, ws)
    refused = propose(ctx, ws, statement)
    assert "states a cause" in refused["error"]
    assert ws.get("post_hoc")[0]["proposal"] is None


def test_the_causal_words_find_what_they_claim_to(unsealed):
    assert CAUSAL_WORDS.search("design led to y") and CAUSAL_WORDS.search("Because of it")
    assert CAUSAL_WORDS.search("design explains most of y") is None  # a plain claim passes


def test_a_proposal_must_name_the_top_block_and_hold_no_number(unsealed):
    ctx, ws = unsealed
    done = run(ctx, ws)
    top = max(done["result"]["blocks"], key=lambda b: b["weight"])["name"]
    other = next(b["name"] for b in done["result"]["blocks"] if b["name"] != top)
    assert "largest weight" in propose(ctx, ws, f"A later study could test {other}.")["error"]
    refused = propose(ctx, ws, f"A later study could test {top}, which holds 40 percent.")
    assert "numbers come from code" in refused["error"]
    assert propose(ctx, ws, f"A later study could test {top}.")["ok"]


def test_a_proposal_for_an_unknown_experiment_is_refused(unsealed):
    ctx, ws = unsealed
    assert "not a dominance analysis" in propose(ctx, ws, "x", "dominance-7")["error"]


def test_a_proposal_for_a_block_with_no_reliable_rank_must_say_so(unsealed):
    ctx, ws = unsealed
    done = run(ctx, ws)
    blocks = done["result"]["blocks"]
    top = max(blocks, key=lambda b: b["weight"])
    for b in blocks:  # every interval covers every weight: no order can be told
        b["ci_low"], b["ci_high"] = 0.0, 1.0
    put(ws, "post_hoc", [{**done, "result": {**done["result"], "blocks": blocks}}])
    refused = propose(ctx, ws, f"A later study could test {top['name']}.")
    assert "cannot be told apart" in refused["error"]
    said = f"A later study could test {top['name']}, whose rank cannot be told apart from others."
    assert propose(ctx, ws, said)["ok"]
