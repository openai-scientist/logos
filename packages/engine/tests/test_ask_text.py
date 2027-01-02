"""The prompt a gate shows keeps every line it was built with: a line late in the prompt (the
proposal the researcher is asked to accept) is shortened, never dropped, while the lines fit."""

from logos_engine.ask_text import ASK_MAX_CHARS, IN_REPORT, capped


def test_a_cut_prompt_keeps_each_line_and_stays_within_its_length():
    nodes = [f"N{i}. " + "an estimate with its interval and its row count " * 4 for i in range(6)]
    prompt = "\n".join(
        ["Decision: choose the findings.", *nodes, "PROPOSAL: confirm 1, 2.", "HINT: type numbers."]
    )
    assert len(prompt) > ASK_MAX_CHARS
    shown = capped(prompt, ASK_MAX_CHARS, IN_REPORT)
    lines = shown.split("\n")
    assert len(shown) <= ASK_MAX_CHARS
    assert lines[0] == "Decision: choose the findings."
    assert [line.split(".")[0] for line in lines[1:7]] == [f"N{i}" for i in range(6)]
    assert "PROPOSAL: confirm 1, 2." in lines and "HINT: type numbers." in lines
    assert lines[-1] == IN_REPORT
    # control: a prompt within the limit is unchanged
    assert capped("Decision: yes.\nPROPOSAL: 1.", ASK_MAX_CHARS, IN_REPORT) == (
        "Decision: yes.\nPROPOSAL: 1."
    )
