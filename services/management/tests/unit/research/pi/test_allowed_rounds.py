from types import SimpleNamespace

from management.research.pi.context import allowed_actions


def _allowed(*, has_records, round_, max_rounds=3):
    config = SimpleNamespace(stage_key="experiment_design", loop_back_to=["hypothesis"])
    app_state = SimpleNamespace(settings=SimpleNamespace(pipelines={"p": [config]}))
    run = SimpleNamespace(pipeline_key="p", iteration=1, interaction_mode="light", round=round_)
    stage_run = SimpleNamespace(stage_key="experiment_design", config_snapshot={})
    return {
        a.action: a.targets
        for a in allowed_actions(
            app_state,
            run,
            "stage_outcome",
            stage_run,
            max_iterations=3,
            max_rounds=max_rounds,
            has_records=has_records,
        )
    }


def test_the_pi_gets_no_loop_back_at_the_last_round():
    last = _allowed(has_records=True, round_=3)
    assert last["send_back"] == ["experiment_design"]  # the stage itself stays for a rerun
    assert "hypothesis" in _allowed(has_records=True, round_=2)["send_back"]
    assert "hypothesis" in _allowed(has_records=False, round_=3)["send_back"]
