import pandas as pd
import pytest
from logos_tables.profiling import profile

from logos_dataset.reading import Loaded, read_dataset
from tests.support import source_frame


@pytest.fixture
def so(so_csv, settings):
    loaded = read_dataset(so_csv, "so.csv")
    return {v.name: v for v in profile(loaded.frame, loaded, settings)}


def _values(variable):
    return {v.value: v for v in variable.values}


def test_jobsat_is_ordinal_numeric_with_na_as_user_missing(so):
    v = so["JobSat"]
    assert (v.type, v.measure, v.measure_source, v.kind) == ("numeric", "ordinal", "code", "single")
    assert v.missing_values == ["NA"] and v.missing_source == "code"
    assert v.summary.n_missing == 10 and v.summary.n_valid == 190
    na = _values(v)["NA"]
    assert na.missing and na.count == 10
    assert v.summary.min == 1 and v.summary.max == 10


def test_email_is_possible_pii_and_lists_nothing(so):
    assert "possible_pii" in so["Email"].flags and so["Email"].values == []


def test_pii_is_found_in_values_even_when_the_name_is_innocent(settings):
    frame = pd.DataFrame({"contact": [f"p{i}@mail.org" for i in range(30)]})
    loaded = Loaded(frame=frame, source=source_frame())
    assert "possible_pii" in profile(frame, loaded, settings)[0].flags


#: A question with a column for each side and a confirmed census, so only a repeat can limit it.
QUESTION = [
    {"kind": "exposure", "coverage": "exact", "column": "x", "coverage_by": "researcher"},
    {"kind": "outcome", "coverage": "exact", "column": "y", "coverage_by": "researcher"},
]
SETTLED = {"sampling": "census", "represents": "yes", "confirmed": True}


def test_pii_variable_lists_no_value_and_no_text_extreme(settings):
    frame = pd.DataFrame({"first_name": ["Ann", "Bob", "Cy", "Di"] * 10})
    v = profile(frame, Loaded(frame=frame, source=source_frame()), settings)[0]
    assert "possible_pii" in v.flags and v.values == [] and v.values_source is None
    assert (v.summary.min, v.summary.max, v.summary.median) == (None, None, None)
    assert v.summary.n_valid == 40 and v.summary.n_distinct == 4


@pytest.mark.parametrize(
    ("column", "levels", "hidden"),
    [
        ("treatment_name", 3, False),  # a category that has a name is no person's name
        ("site_name", 4, False),
        ("filename", 3, False),  # "name" inside another word
        ("hostname", 3, False),
        ("Name", 2, True),  # fifty people, twenty turns each: few distinct values, still names
        ("fname", 2, True),
        ("lname", 2, True),
        ("forename", 2, True),
        ("studentname", 2, True),
        ("clientname", 2, True),
        ("mother_name", 2, True),
        ("doctor_name", 2, True),
        ("nombre", 2, True),
        ("full_nm", 2, True),
        ("FirstName", 4, True),  # a person's name hides its values whatever its levels
        ("username", 4, True),
        ("name", 40, True),  # a bare name column of mostly distinct values
        ("drug_name", 40, True),  # control: the same name with distinct values is hidden
    ],
)
def test_a_name_hides_values_only_for_people_or_distinct_values(settings, column, levels, hidden):
    frame = pd.DataFrame({column: [f"v{i % levels}" for i in range(40)]})
    v = profile(frame, Loaded(frame=frame, source=source_frame()), settings)[0]
    assert ("possible_pii" in v.flags) is hidden
    assert (v.values == []) is hidden


def test_a_numeric_pii_column_keeps_no_statistic_and_no_digit_in_the_card(settings):
    from logos_dataset.card import build_card, render_markdown

    phones = [5_551_230_000 + 37 * i for i in range(40)]
    frame = pd.DataFrame({"phone": phones, "age": list(range(20, 60))})
    loaded = Loaded(frame=frame, source=source_frame())
    variables = profile(frame, loaded, settings)
    v = variables[0]
    assert "possible_pii" in v.flags and v.values == []
    assert (v.summary.min, v.summary.max, v.summary.mean, v.summary.median) == (None,) * 4
    assert (v.summary.p25, v.summary.p75, v.summary.sd) == (None,) * 3
    assert v.summary.n_valid == 40 and v.summary.n_missing == 0
    card = build_card(loaded, variables, settings, {}, [], len(loaded.frame))
    for text in (card.model_dump_json(), render_markdown(card)):
        for phone in phones:
            assert str(phone)[:7] not in text  # no run of the source digits
        assert "age" in text


def _profile_one(frame, settings, **loaded_fields):
    loaded = Loaded(frame=frame, source=source_frame(), **loaded_fields)
    return profile(frame, loaded, settings)[0]


def test_no_sentence_reaches_the_card_files_or_the_prompt(settings):
    from logos_contract.artifacts import DataCard

    from logos_dataset.card import build_card, render_markdown

    sentences = [f"Distinct private sentence {i} about someone" for i in range(40)]
    frame = pd.DataFrame({"comment": sentences, "q": ["a", "b"] * 20})
    loaded = Loaded(frame=frame, source=source_frame())
    card = build_card(loaded, profile(frame, loaded, settings), settings, {}, [], len(loaded.frame))
    card = DataCard.model_validate_json(card.model_dump_json())
    from logos_dataset import describe

    texts = [
        card.model_dump_json(),
        render_markdown(card),
        str(describe.variable_view(card.variables[0].model_dump(mode="json"))),
    ]
    assert all("Distinct private sentence" not in t for t in texts)


def test_levels_below_min_cell_are_merged_and_their_text_is_not_listed(settings):
    frame = pd.DataFrame(
        {"q": ["common"] * 30 + ["other"] * 20 + ["rare one"] * 2 + ["rare two"] * 3}
    )
    v = _profile_one(frame, settings)
    assert [(x.value, x.count) for x in v.values] == [
        ("common", 30),
        ("other", 20),
        ("<2 levels below min_cell>", None),
    ]
    assert "rare" not in v.model_dump_json()


def test_one_rare_level_is_not_the_total_less_the_listed_counts(settings):
    frame = pd.DataFrame({"g": ["a"] * 50 + ["b"] * 40 + ["rare"] * 2})
    v = _profile_one(frame, settings)
    listed = sum(x.count for x in v.values if x.count is not None)
    # the smallest listed level joins the rare one: the leftover rows are no single level's size
    assert [(x.value, x.count) for x in v.values] == [
        ("a", 50),
        ("<2 levels below min_cell>", None),
    ]
    assert v.summary.n_valid - listed == 42
    assert "rare" not in v.model_dump_json() and '"b"' not in v.model_dump_json()


def test_a_column_of_few_rows_publishes_no_statistic(settings):
    few = pd.DataFrame({"n": [1.5, 2.5, 9.0, 40.0]})
    v = _profile_one(few, settings)
    assert v.summary.n_valid == 4 and v.summary.n_distinct == 4
    assert {v.summary.mean, v.summary.sd, v.summary.min, v.summary.median, v.summary.max} == {None}
