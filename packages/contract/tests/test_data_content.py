"""The content hash ignores how a table was saved and follows its data; the claim id follows the
claim, not the run."""

import io

from logos_contract.data_content import content_sha256_of_stream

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
