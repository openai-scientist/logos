"""The kinds of Workspace are declared once, and the kernel reads them there."""

from management.workspace import kinds, router


def test_every_kind_is_declared_once_and_a_project_may_create_each():
    assert list(kinds.registry()) == list(kinds.NAMES)
    for name in kinds.NAMES:
        assert router.WorkspaceCreate(kind=name, name="w").kind == name
