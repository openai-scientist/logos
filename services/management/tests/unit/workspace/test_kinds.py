"""The kinds of Workspace are declared once, and the kernel reads them there."""

import pytest

from management.workspace import kinds, router


def test_every_kind_is_declared_once_and_a_project_may_create_each():
    assert list(kinds.registry()) == list(kinds.NAMES)
    for name in kinds.NAMES:
        assert router.WorkspaceCreate(kind=name, name="w").kind == name


def test_a_registry_nobody_filled_says_what_to_import(monkeypatch):
    """An empty answer would read as a platform with no kind of Workspace."""
    monkeypatch.setattr(kinds, "_registry", {})
    for read in (kinds.registry, kinds.links, kinds.toolkits, lambda: kinds.kind_of("data")):
        with pytest.raises(RuntimeError, match="import management.workspace.every_kind"):
            read()
