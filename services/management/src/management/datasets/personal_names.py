"""Whether a column's name alone reads as personal, for the pages that show a table before the
assistant has read its column names (the upload profile, a table opened in the explorer). Once a
person or the assistant has named the columns (``personal_columns``), that answer is used."""

import re

_NAME_TOKENS = frozenset({"name", "fullname", "firstname", "lastname", "surname", "hoten"})
_ID_TOKENS = frozenset({"ssn", "passport", "cccd", "cmnd", "nationalid", "taxid"})
# `<who>_id` names a person; a bare `id` or `run_id` does not.
_PERSON_TOKENS = frozenset(
    {"student", "patient", "user", "customer", "employee", "person", "member", "citizen"}
)


def guess_personal_column(header: str) -> bool:
    tokens = [t for t in re.split(r"[^a-z0-9]+", header.lower()) if t]
    joined = "".join(tokens)
    if joined in _NAME_TOKENS or "name" in tokens or joined in _ID_TOKENS:
        return True
    if set(tokens) & _ID_TOKENS:
        return True
    return len(tokens) >= 2 and tokens[-1] == "id" and tokens[-2] in _PERSON_TOKENS
