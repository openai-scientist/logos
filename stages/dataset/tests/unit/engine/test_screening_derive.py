"""The screening is a derived object of the stage: who waits for it, and who does not."""

from __future__ import annotations

from logos_dataset import engine, mapping


def test_the_screening_is_derived_and_every_look_waits_for_it():
    spec = engine.harness_spec()
    assert [d.name for d in spec.derives] == ["description", "screening"]
    assert spec.look_needs == ("description", "screening")
    assert spec.settle is not None  # the kinds and the confirmations still settle between tools


def test_only_the_items_that_read_no_finding_do_not_wait_for_the_screening():
    free = {i.key for i in engine.CONTRACT if "screening" not in i.needs}
    assert free == engine._NOT_SCREENED


def test_every_item_but_the_sources_and_their_profile_waits_for_the_description():
    waiting = {i.key for i in engine.CONTRACT if "description" in i.needs}
    assert waiting == {i.key for i in engine.CONTRACT} - engine._NOT_DESCRIBED
    assert {"sources", "table_model", "profile_quality"} == engine._NOT_DESCRIBED


def test_the_description_of_the_columns_waits_for_nothing_and_every_other_tool_waits_for_it():
    spec = engine.harness_spec()
    by_name = {ht.tool.name: ht for ht in spec.tools}
    assert by_name["describe_columns"].needs == ()
    others = [ht for n, ht in by_name.items() if n != "describe_columns"]
    assert all("description" in ht.needs for ht in others)
    never = engine._NOT_WAITING - {"describe_columns"}
    assert all("screening" not in by_name[n].needs for n in never)
    assert all(
        "screening" in by_name[n].needs
        for n in ("set_dictionary_row", "propose_check", "write_recipe_step", "investigate")
    )


def test_the_description_is_a_derived_object_of_the_model_slot_read_from_the_profile():
    d = engine.DESCRIPTION
    assert (d.name, d.slot, set(d.reads)) == (
        "description",
        "model",
        {"table_model", "profile", "documents"},
    )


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
