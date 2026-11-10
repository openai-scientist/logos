"""The content hash ignores how a table was saved and follows its data; the claim id follows the
claim, not the run."""

import io

from logos_contract.artifacts import claim_id
from logos_contract.data_content import content_sha256, content_sha256_of_stream

CSV = 'id,group,score\n1,a,3.5\n2,b,4.0\n3,a,"x, y"\n'


def of(text: str | bytes, name: str = "d.csv") -> str | None:
    raw = text if isinstance(text, bytes) else text.encode()
    return content_sha256_of_stream(io.BytesIO(raw), name)


def test_a_file_saved_again_with_shuffled_rows_columns_crlf_and_another_encoding_is_equal():
    shuffled = 'score,id,group\r\n"x, y",3,a\r\n4.0,2,b\r\n3.5,1,a\r\n\r\n'
    assert of(shuffled) == of(CSV)
    assert of(shuffled.encode("utf-16")) == of(CSV)
    assert of(b"\xef\xbb\xbf" + CSV.encode()) == of(CSV)


def test_one_changed_cell_gives_another_hash():
    assert of(CSV.replace("4.0", "4.1")) != of(CSV)
    assert of(CSV.replace("2,b", "2,a")) != of(CSV)  # same values, another row pairing


def test_a_duplicated_row_and_a_renamed_column_change_the_hash():
    assert of(CSV + "1,a,3.5\n") != of(CSV)
    assert of(CSV.replace("score", "points")) != of(CSV)


def test_the_hash_of_a_file_on_disk_equals_the_hash_of_its_bytes(tmp_path):
    path = tmp_path / "d.csv"
    path.write_bytes(CSV.encode())
    assert content_sha256(path, "d.csv") == of(CSV)


def test_a_tab_file_uses_tabs_and_another_format_has_no_hash():
    assert of(CSV.replace(",", "\t").replace('"x\t y"', "x y"), "d.tsv") is not None
    assert of(CSV, "d.xlsx") is None
    assert of("", "d.csv") is None


KEY = "remote|pay|>0"
POP = [{"variable": "country", "levels": ["DE"]}]


def test_the_claim_id_is_equal_for_the_same_claim_and_differs_for_a_changed_contrast():
    same = [claim_id(KEY, "md", "mean", POP, "no", "yes") for _ in range(2)]
    assert same[0] == same[1] and same[0].startswith(f"{KEY}#")
    assert claim_id(KEY, "md", "mean", POP, "yes", "yes") != same[0]
    assert claim_id(KEY, "md", "mean", POP, "no", "no") != same[0]
    assert claim_id(KEY, "md", "mean", [], "no", "yes") != same[0]
    assert claim_id(KEY, "md", "mean", POP, " NO ", "yes") == same[0]
