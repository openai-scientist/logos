"""The profile a stage run asks for: the case domain and the PI's research type, each only when
the engine supports that axis on its own."""

from types import SimpleNamespace

from logos_contract.review import ResearchProfile

from management.research.orchestrator import _engine_profile

CAPS = SimpleNamespace(
    exact_support=lambda profile: (
        profile
        in (ResearchProfile(domain="education"), ResearchProfile(research_type="comparison"))
    )
)


def run(domains, charter=None):
    return SimpleNamespace(research_case={"domains": domains, "charter": charter})


def charter(research_type):
    return {"profile": {"domain": None, "research_type": research_type}}


def test_the_domain_and_the_charter_research_type_are_both_used():
    profile = _engine_profile(run([" Physics", "Education"], charter("comparison")), CAPS)
    assert profile == ResearchProfile(domain="education", research_type="comparison")


def test_an_unsupported_research_type_is_left_out():
    profile = _engine_profile(run(["education"], charter("causal")), CAPS)
    assert profile == ResearchProfile(domain="education")


def test_without_a_charter_only_the_domain_is_used():
    assert _engine_profile(run(["education"]), CAPS) == ResearchProfile(domain="education")
    assert _engine_profile(run(["education"], {"objectives": ["x"]}), CAPS).research_type is None


def test_nothing_supported_gives_the_base_profile():
    assert _engine_profile(run(["physics"], charter(None)), CAPS) == ResearchProfile()
