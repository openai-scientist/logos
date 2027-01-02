"""A number of a card nothing gives stands beside its sentence, and the assistant is told."""

import asyncio

from management.workspace import show


def test_a_number_is_marked_beside_its_sentence_and_a_true_one_names_its_record(monkeypatch):
    """29 of 30 reasons refused in live studies said a true number under another reference."""

    async def given(_app, _workspace, ref):
        return [{"yes": 320, "no": 130, "less": -57.909, "level": 0.95,
                 "price": 17897.4}] if ref == "run-9" else []  # fmt: skip

    async def shown(*_args):
        # the assistant gave 7777 to the tool itself: read back, it proves nothing
        return [(['{"yes": 320, "no": 130, "limit": 7777}'], {"limit": 7777}, ["run-9", "x"])]

    async def persons(*_args):
        return ["filming costs $250 per stone"]

    for name, made in (("_given_by", given), ("_shown", shown), ("persons_words", persons)):
        monkeypatch.setattr(show, name, made)

    def card(says, ref):
        (one,) = asyncio.run(show.marked(None, None, [{"says": says, "ref": ref, "source": "s"}]))
        return one["ref"], one.get("not_found")

    assert card("320 yes and 130 no", "table-1") == ("run-9", None)
    assert card("320 said yes", "") == ("run-9", None)
    assert card("you pay $250 per stone", "table-1") == ("table-1", None)
    assert card("$57.91 less, with a 95% range", "run-9") == ("run-9", None)
    assert card("fell by 57.91", "run-9") == card("-57.91", "run-9") == ("run-9", None)
    assert card("it rose, +57.91", "run-9") == ("run-9", ["+57.91"])
    assert card("from 10%-20%, a 99% range", "run-9") == ("run-9", ["10%", "20%", "99%"])
    assert card("321 said yes, 130 no", "table-1") == ("table-1", ["321"])
    assert card("at most 7777 rows", "") == ("", ["7777"])
    # 1230-084059-b118: "about $17,900" stood on the first page as a number nobody found
    assert card("about $17,900 more", "run-9") == ("run-9", None)
    assert card("about $17,800 more", "run-9") == ("run-9", ["17,800"])
    marked = [{"says": "321 said yes", "ref": "", "not_found": ["321"],
               "why": "Not found among this study's results: 321. If it is meant as a result, "
                      "check it."}]  # fmt: skip
    assert asyncio.run(show.marked(None, None, [{"says": "321 said yes"}])) == marked
    assert show.to_correct(marked) == [f"321 said yes ({marked[0]['why']})"]
