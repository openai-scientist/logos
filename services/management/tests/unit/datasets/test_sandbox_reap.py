"""A data sandbox made by an earlier start of the process is held by no turn (the turns keep
their sandbox in memory): the start reaps it. Those of this start, and other containers, stay."""

from types import SimpleNamespace

from management.workspace.data import sandbox


class Engine:
    def __init__(self, containers):
        self.all = containers
        self.asked = None

    @property
    def containers(self):
        return self

    def list(self, all, filters):  # noqa: A002 - the docker client's own names
        self.asked = filters
        wanted = filters["label"].split("=")
        return [c for c in self.all if c.labels.get(wanted[0]) == wanted[1]]


def _container(boot):
    made = SimpleNamespace(labels={sandbox.KIND_LABEL: "data", sandbox.BOOT_LABEL: boot})
    made.removed = False

    def remove(force):
        made.removed = force

    made.remove = remove
    return made


def test_only_the_sandboxes_of_an_earlier_start_are_removed():
    old, mine = _container("an-earlier-start"), _container(sandbox.BOOT)
    other = SimpleNamespace(labels={}, removed=False)
    engine = Engine([old, mine, other])
    assert sandbox.reap_orphans(engine) == 1
    assert old.removed and not mine.removed and not other.removed
    assert engine.asked == {"label": f"{sandbox.KIND_LABEL}=data"}


def test_every_sandbox_carries_its_kind_and_its_start():
    found = sandbox.client_and_options(SimpleNamespace(workspace_sandbox=None))
    if found is None:  # no docker here: the labels are checked where it runs
        return
    _, options = found
    assert options.labels == {sandbox.KIND_LABEL: "data", sandbox.BOOT_LABEL: sandbox.BOOT}
    assert options.network_mode == "none"
