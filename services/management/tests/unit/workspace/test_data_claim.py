"""The claim a published data version states is the level its handoff reaches: a seal on time
allows a confirmatory claim, the readiness of the handoff grants it."""

from management.workspace.data.lifecycle import claim_of


def test_a_seal_on_time_claims_confirmation_only_where_the_handoff_reaches_it():
    assert claim_of("confirmatory", {"level": "confirmation"}) == "confirmatory"
    assert claim_of("confirmatory", {"level": "analysis"}) == "exploratory"
    assert claim_of("confirmatory", {"level": "exploration"}) == "exploratory"
    assert claim_of("confirmatory", None) == "exploratory"
    # no readiness raises a claim the seal does not allow
    assert claim_of("exploratory", {"level": "confirmation"}) == "exploratory"
