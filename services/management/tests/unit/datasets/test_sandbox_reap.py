"""A data sandbox opened by an earlier start of the process is held by no turn (the turns keep
their sandbox in memory): the next start removes it, by the id the list on disk kept. The Docker
proxy lists no container, so nothing else is looked for; those of this start stay."""

from types import SimpleNamespace

from management.workspace import sandbox


class Engine:
    """A Docker client that knows containers only by id, as the proxy allows."""

    def __init__(self, ids):
        self.removed: list[str] = []
        self.known = set(ids)

    @property
    def containers(self):
        return self

    def get(self, container_id):
        if container_id not in self.known:
            raise LookupError(container_id)
        return SimpleNamespace(remove=lambda force: self.removed.append(container_id))


def test_only_the_sandboxes_an_earlier_start_left_open_are_removed(tmp_path):
    held = sandbox.SandboxRegistry(tmp_path / sandbox.REGISTRY)
    held.opened("c-mine")  # this start
    held._write({**held._read(), "c-old": "an-earlier-start", "c-gone": "an-earlier-start"})
    engine = Engine(["c-mine", "c-old"])  # c-gone was removed by hand meanwhile
    assert sandbox.reap_orphans(engine, held) == 1
    assert engine.removed == ["c-old"]
    assert held._read() == {"c-mine": sandbox.BOOT}  # both orphans leave the list
    held.closed("c-mine")
    assert held._read() == {}


def test_every_sandbox_has_no_network_and_carries_its_kind_and_its_start(monkeypatch):
    engine = SimpleNamespace(
        images=SimpleNamespace(get=lambda name: SimpleNamespace(id="sha256:abc")),
        containers=SimpleNamespace(),
    )
    monkeypatch.setattr("docker.from_env", lambda: engine)
    _, options = sandbox.client_and_options(SimpleNamespace(workspace_sandbox=None))
    assert options.labels == {sandbox.KIND_LABEL: "data", sandbox.BOOT_LABEL: sandbox.BOOT}
    assert options.network_mode == "none"
    assert options.image == "sha256:abc"  # the image itself, not a tag that may move
