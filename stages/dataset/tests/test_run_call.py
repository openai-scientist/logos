"""A run of the agent's code names the tool call that ran it, so the analysis registry is matched
to the calls by id."""

from logos_data.record import MemoryRecord


def test_a_run_names_the_call_that_ran_it_and_one_without_keeps_its_id():
    from logos_data.objects import Run
    from logos_dataset.runs import add_run

    record = MemoryRecord()
    named = add_run(record, command="c", image="i", version_id="v", execution_status="succeeded",
                    output_status="shown", call_id="call_7")  # fmt: skip
    assert named.call_id == "call_7"
    plain = Run(command="c", image="i", execution_status="succeeded", output_status="shown",
                sequence=0)  # fmt: skip
    assert "call_id" not in plain.model_dump(mode="json")
