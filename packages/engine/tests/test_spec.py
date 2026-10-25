import pytest
from logos_contract import GateKind, InteractionMode, Phase

from logos_engine import EngineSpec, GateSpec, SpecError, Step, StepResult

SCHEMAS = {"out.md": "demo.out/v1"}


def _run(ctx):
    return StepResult()


def _steps():
    return [Step("a", "A", Phase.drafting, _run), Step("b", "B", Phase.reviewing, _run)]


def _gate(key="g", after="a", modes=frozenset({InteractionMode.light})):
    return GateSpec(key, GateKind.artifact_review, after, modes, lambda c: ("p", ["out.md"]), _run)


def _spec(**kw):
    base = dict(
        engine_key="demo",
        version="1",
        steps=_steps(),
        primary_artifact="out.md",
        output_schemas=SCHEMAS,
    )
    return EngineSpec(**{**base, **kw})


def test_valid_spec_builds():
    spec = _spec(edges={"b": ["a"]}, max_loops={("b", "a"): 2}, gates=[_gate()])
    assert spec.index("b") == 1 and spec.gates_after("a")[0].key == "g"


@pytest.mark.parametrize(
    "kw",
    [
        dict(edges={"a": ["zzz"]}),  # unknown target
        dict(edges={"zzz": ["a"]}),  # unknown source
        dict(edges={"b": ["a"]}),  # back edge without max_loops
        dict(max_loops={("b", "a"): 1}),  # max_loops for an edge that is not declared
        dict(gates=[_gate(after="zzz")]),  # gate after an unknown step
        dict(gates=[_gate(modes=frozenset({InteractionMode.auto}))]),  # no mid gate in auto
        dict(gates=[_gate(f"g{i}") for i in range(4)]),  # more than three declared in light
        dict(gates=[_gate("g"), _gate("g")]),  # duplicate gate key
        dict(primary_artifact="other.md"),  # primary not declared
        dict(output_schemas={"out.md": "other.out/v1"}),  # schema not under the engine key
        dict(output_schemas={"../out.md": "demo.out/v1"}, primary_artifact="../out.md"),
        dict(steps=[]),
        dict(engine_key="Demo"),
        dict(activity_types=["other.thing"]),
    ],
)
def test_inconsistent_spec_is_rejected(kw):
    with pytest.raises(SpecError):
        _spec(**kw)
