"""Every sandbox container is created with the limits, whatever the SDK passes."""

from types import SimpleNamespace

from management.workspace.sandbox import LIMITS, Limited


def test_a_container_is_created_with_the_limits_and_the_rest_passes_through():
    made: list[dict] = []
    engine = SimpleNamespace(
        containers=SimpleNamespace(create=lambda **kw: made.append(kw) or "c", get=lambda i: i),
        images="images",
    )
    limited = Limited(engine)
    assert limited.containers.create(image="x", network_mode="none") == "c"
    assert made == [{"image": "x", "network_mode": "none", **LIMITS}]
    assert limited.images == "images" and limited.containers.get("id") == "id"
