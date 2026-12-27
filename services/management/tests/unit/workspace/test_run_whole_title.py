"""A run named by the first words of its hypothesis is listed under all of them."""

from management.workspace.runs import whole_title

FULL = "Adding sleep to age and caffeine will reduce prediction error by more than one millisecond."


def test_a_cut_title_is_completed_from_its_text():
    assert whole_title("Adding sleep to age and caffeine will…", ["Other", FULL]) == FULL


def test_other_titles_stay():
    assert whole_title("Reaction data", [FULL]) == "Reaction data"
    assert whole_title("Another study of the same thing…", [FULL]).endswith("thing…")
    assert whole_title("Adding…", [FULL]) == "Adding…"  # too short to be sure
    assert whole_title(None, [FULL]) is None
