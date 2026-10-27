import hashlib

from logos_dataset.data.sources import read_source


def test_read_source_hashes_the_file_bytes(tmp_path):
    path = tmp_path / "a.csv"
    path.write_bytes(b"id,x\n1,a\n2,b\n3,c\n")
    frame, info = read_source(path, "a.csv", "s1", "primary", "CC-BY", 1_000_000)
    assert info.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert (info.rows, info.columns, info.role, info.licence) == (3, 2, "primary", "CC-BY")
    assert len(frame) == 3
