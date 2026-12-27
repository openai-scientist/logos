"""The kinds of Workspace are declared once, and the kernel reads them there."""

import inspect

from management.workspace import exposure, kinds, links, router, turns


def test_every_kind_is_declared_once_and_a_project_may_create_each():
    assert list(kinds.registry()) == list(kinds.NAMES)
    for name in kinds.NAMES:
        assert router.WorkspaceCreate(kind=name, name="w").kind == name


def test_links_and_toolkits_come_from_the_declared_kinds():
    assert kinds.links() == {
        ("data", "question"): "data.handoff",
        ("explore", "question"): "explore.nomination",
        ("question", "design"): "question.handed",
        ("design", "execution"): "design.handed",
        ("execution", "writing"): "execution.package",
    }
    assert set(turns.DEFAULT_TOOLKITS) == {"data", "question", "design", "execution"}
    assert kinds.kind_of("data").reads_datasets and not kinds.kind_of("question").reads_datasets


def test_the_kernel_branches_on_no_kind_name_where_the_registry_answers():
    assert 'kind != "data"' not in inspect.getsource(exposure.scope_of)
    assert "LINKS = {" not in inspect.getsource(links)
