"""The table is built again before a publication: a rebuild that could not run is tried once
more and is reported as not run, never as another table."""


async def test_a_rebuild_that_did_not_run_is_tried_again_and_is_no_mismatch(monkeypatch):
    from logos_dataset.rebuild import RebuildError

    from management.workspace.data import lifecycle

    calls = []

    def flaky(table, recipe, hidden):
        calls.append(table)
        if len(calls) != 2:
            raise RebuildError("no container")
        return {"output_sha256": "a"}

    monkeypatch.setattr(lifecycle, "rebuild_table_elsewhere", flaky)
    assert await lifecycle._rebuilt(None, b"", [], None) == ({"output_sha256": "a"}, "")
    calls.extend([b"", b""])
    assert await lifecycle._rebuilt(None, b"", [], None) == (None, "no container")
