"""A fork one of whose configurations stopped with an error runs again (I16: the untuned fork
lost the declared method's class, a platform fault, and stayed "done" with no result for it)."""

from management.workspace.execution.service import config_stopped


def test_a_fork_with_a_configuration_stopped_by_an_error_runs_again():
    stopped = {
        "status": "done",
        "result": {
            "not_computed": [
                "C2 against C1: no prediction to score on the sealed rows.",
                "C2 (own:lr_balanced_prior_corrected) stopped with an error.",
            ]
        },
    }
    assert config_stopped(stopped)
    assert not config_stopped({"status": "done", "result": {"not_computed": []}})
    assert not config_stopped(
        {"status": "done", "result": {"not_computed": ["C2 against C1: fewer than two folds."]}}
    )
    assert not config_stopped(None)


def test_a_fork_run_again_after_the_reading_is_read_from_its_new_run(monkeypatch):
    """The family reading froze the fork as "stopped with an error"; the fork ran again after
    the platform fault was fixed, and the package reads that new run, the main readings frozen."""
    from types import SimpleNamespace

    from logos_execution.forks import ForkReading

    from management.workspace.execution import service

    def reading(**kw):
        base = {"design": "d2", "member": "m2", "part": "sealed", "fork": "no_tuning",
                "name": "no tuning", "kind": "run"}  # fmt: skip
        return ForkReading.model_validate({**base, **kw})

    stale = reading(why="C2 stopped with an error.")
    seeds = reading(fork="unseen_seeds_recheck", name="unseen seeds recheck", key="C2-C1")
    new = reading(key="C2-C1", decision=None, holds=True)
    state = SimpleNamespace(
        analyses=[],
        reading={"seq": 91, "readings": [], "forks": [stale.model_dump(), seeds.model_dump()]},
        forks={
            ("d2", "sealed", "no_tuning"): {"status": "done", "seq": 248},
            ("d2", "sealed", "unseen_seeds_recheck"): {"status": "done", "seq": 70},
        },
    )
    monkeypatch.setattr(service, "members_of", lambda s: ([SimpleNamespace(design="d2")], []))
    monkeypatch.setattr(service, "_fork_readings", lambda s, members, frozen: [new, seeds])
    out = service._carried_out(state)
    assert [(f.fork, f.key, f.holds) for f in out] == [
        ("no_tuning", "C2-C1", True),
        ("unseen_seeds_recheck", "C2-C1", None),
    ]
