"""What the spans of a whole run say about how the stage uses the harness."""

from __future__ import annotations

from collections import Counter

from tests.flow.test_dataset_engine import flow


def _spans(h) -> list[dict]:
    return [e.payload for e in h.platform.of_type("dataset.span")]


async def test_the_description_of_the_columns_is_one_fan_out_with_a_span_per_batch(tmp_path):
    h, model, _ = await flow(tmp_path, fresh=True)
    kinds = Counter(s["kind"] for s in _spans(h))
    # one batch of the standard table: the describe call ran through the harness fan-out, which
    # emits its own span beside the span of the call
    assert model.structured["describe"] == 1
    assert kinds["fanout"] == 1
    assert [s["name"] for s in _spans(h) if s["kind"] == "fanout"] == ["describe[0]"]


async def test_no_derived_object_is_dropped_because_of_what_it_wrote_itself(tmp_path):
    h, _, _ = await flow(tmp_path, fresh=True)
    derived = [s for s in _spans(h) if s["kind"] == "derive"]
    assert derived and {s["name"] for s in derived} == {"screening"}
    assert [s for s in derived if s["result"] == "cancelled"] == []
