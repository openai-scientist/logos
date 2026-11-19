"""The screen that picks the default adjustment set reads no confirmation row.

The table of ``world.make_frame`` is the reference."""


def test_the_screen_reads_no_confirmation_row(fresh):
    (job,) = fresh[0].screened
    for item in job.table.calls:
        assert item.args["rows"]["parts"] == ["reserve"]
