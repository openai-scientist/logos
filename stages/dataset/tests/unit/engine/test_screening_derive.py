"""The screening is a derived object of the stage: who waits for it, and who does not."""

from __future__ import annotations

from logos_dataset import engine, mapping


def test_the_screening_is_derived_and_every_look_waits_for_it():
    spec = engine.harness_spec()
    assert [d.name for d in spec.derives] == ["screening"]
    assert spec.look_needs == ("screening",)
    assert spec.settle is not None  # the kinds and the confirmations still settle between tools


def test_only_the_items_that_read_no_finding_do_not_wait_for_the_screening():
    free = {i.key for i in engine.CONTRACT if not i.needs}
    assert free == engine._NOT_SCREENED
    assert all(i.needs == ("screening",) for i in engine.CONTRACT if i.key not in free)


def test_the_description_of_the_columns_and_the_tools_that_never_read_it_run_beside_the_screening():
    spec = engine.harness_spec()
    free = {ht.tool.name for ht in spec.tools if not ht.needs}
    assert "describe_columns" in free and free >= engine._NOT_WAITING
    assert {ht.tool.name for ht in spec.tools if ht.defers} <= free
    assert {
        "set_dictionary_row",
        "propose_check",
        "write_recipe_step",
        "investigate",
    } & free == set()
    assert all(ht.needs == ("screening",) for ht in spec.tools if ht.tool.name not in free)


def test_the_screening_reads_what_a_description_and_a_new_question_write():
    reads = set(mapping.SCREENING.reads)
    assert {
        "dictionary",
        "data_card",
        "question_map",
        "outcome",
        "cleaning_recipe",
        "split",
    } <= reads
