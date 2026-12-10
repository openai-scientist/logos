"""Normalize references to retrieved chunks in a model-generated answer."""

import re

# Bound the amount of work regardless of what a model writes in a range.
_REFERENCE = re.compile(
    r"\[(\d+)\]\s*[\-–—]\s*\[(\d+)\]|\[(\d+(?:\s*[,\-–—]\s*\d+)*)\]"
)
_PART = re.compile(r"(\d+)(?:\s*([\-–—])\s*(\d+))?")


def normalize_citations(answer: str, chunk_count: int) -> tuple[str, list[int]]:
    """Return canonical valid references and their distinct numbers in first-use order.

    Comma groups and inclusive ranges, including ``[1]–[6]``, are supported.
    Invalid references are removed; the caller must still check claim support.
    """
    seen: dict[int, None] = {}

    def replace(match: re.Match[str]) -> str:
        numbers: list[int] = []
        if match.group(1) is not None:
            parts = [(int(match.group(1)), int(match.group(2)))]
        else:
            parts = [
                (int(part.group(1)), int(part.group(3) or part.group(1)))
                for part in _PART.finditer(match.group(3))
            ]
        for start, stop in parts:
            for number in range(max(1, start), min(chunk_count, stop) + 1):
                if number not in numbers:
                    numbers.append(number)
                    seen[number] = None
        return "".join(f"[{number}]" for number in numbers)

    return _REFERENCE.sub(replace, answer), list(seen)
