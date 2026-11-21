"""Classification of terms, and the one gate that decides what may reach shared storage."""

import pytest

from logos_connectors.errors import ConnectorError
from logos_connectors.licence import classify, refuse_unless_redistributable


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("CC0-1.0", "open"),
        ("cc0", "open"),
        ("Public Domain", "open"),
        ("MIT", "open"),
        ("CC-BY-4.0", "attribution"),
        ("cc by 4.0", "attribution"),
        ("ODbL-1.0", "attribution"),
        ("odc-odbl", "attribution"),
        ("Creative Commons Attribution 4.0 International", "attribution"),
        ("Open Government Licence v3.0", "attribution"),
        ("uk-ogl", "attribution"),
        ("OGL-Canada-2.0", "attribution"),
        ("etalab-2.0", "attribution"),
        ("NLOD-2.0", "attribution"),
        ("dl-de-by-2.0", "attribution"),
        ("CC-BY-NC-4.0", "no_redistribution"),
        ("cc-by-nd", "no_redistribution"),
        ("All rights reserved", "no_redistribution"),
        ("Data Use Agreement", "no_redistribution"),
        (None, "unknown"),
        ("", "unknown"),
        ("   ", "unknown"),
        ("Licence of the Institute of Things", "unknown"),
        # As the live repositories write them (CKAN, Dataverse, DataCite, OpenML, 2026-11-21).
        ("Open Government Licence - Canada", "attribution"),
        ("CC BY 4.0 Attribution 4.0 International", "attribution"),
        ("Attribution 4.0 International (CC BY 4.0)", "attribution"),
        ("CC0: Public Domain", "open"),
        ("Open Database License (ODbL) + Database Content License(DbCL)", "attribution"),
        ("CC BY-SA 4.0", "attribution"),
        ("Creative Commons Attribution-NonCommercial 4.0 International", "no_redistribution"),
        ("CC BY-NC-ND 4.0", "no_redistribution"),
        ("Attribution-NonCommercial-ShareAlike 4.0 International", "no_redistribution"),
        # A licence name inside other terms is not those terms: the researcher reads them.
        ("AUSSDA Scientific Use Licence for data and CC BY for documentation", "unknown"),
        ("Public", "unknown"),
        ("other-open", "unknown"),
        ("Attribution required, no resale", "unknown"),
        ("Database: Open Database, Contents: Database Contents", "unknown"),
    ],
)
def test_terms_fall_in_one_of_four_classes(text, expected):
    assert classify(text) == expected


def test_an_invented_name_is_not_guessed_at():
    """A repository that writes its own licence name leaves the terms unread, so the researcher
    reads them. Guessing would be the one failure that cannot be noticed."""
    assert classify("Open-ish for research use") == "unknown"


@pytest.mark.parametrize("licence_class", ["open", "attribution"])
def test_redistributable_terms_pass_without_anything_to_confirm(licence_class):
    refuse_unless_redistributable(licence_class, confirmed=False)


def test_unread_terms_are_refused_until_the_researcher_records_that_they_read_them():
    with pytest.raises(ConnectorError) as raised:
        refuse_unless_redistributable("unknown", confirmed=False)
    assert raised.value.reason == "licence_unconfirmed"
    refuse_unless_redistributable("unknown", confirmed=True)


def test_terms_that_forbid_redistribution_are_refused_however_they_are_confirmed():
    """The asymmetry, asserted from the side that would be tempting to make consistent: a
    confirmation asserts a fact about unread terms, and there is no fact to assert about terms
    that already forbid this. A later change making both classes overridable fails here."""
    for confirmed in (False, True):
        with pytest.raises(ConnectorError) as raised:
            refuse_unless_redistributable("no_redistribution", confirmed=confirmed)
        assert raised.value.reason == "licence_not_redistributable"


def test_the_refusal_names_the_route_that_works():
    """A refusal that only says no sends the researcher to ask a human what to do instead."""
    with pytest.raises(ConnectorError) as raised:
        refuse_unless_redistributable("no_redistribution", confirmed=True)
    assert "local runner" in raised.value.message
