"""Check controlled fixture hashes, page spans and selected-source identities."""

import argparse
import hashlib
import json
from pathlib import Path


def validate(corpus):
    errors = []
    documents = {doc["sha256"]: doc for doc in corpus["documents"]}
    for digest, doc in documents.items():
        actual = hashlib.sha256(
            "\f".join(page["text"] for page in doc["pages"]).encode()
        ).hexdigest()
        if actual != digest:
            errors.append(f"invalid hash: {doc['id']}")
    for case in corpus["cases"]:
        for criterion in case["gold"]["criteria"]:
            for alt in criterion["alternatives"]:
                document = documents.get(alt["sha256"])
                if not document or alt["sha256"] not in case["source_hashes"]:
                    errors.append(f"invalid source: {case['id']}")
                    continue
                page = next((p for p in document["pages"] if p["page"] == alt["page"]), None)
                if not page or not alt["text"] or alt["text"] not in page["text"]:
                    errors.append(f"invalid span: {case['id']}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    args = parser.parse_args()
    errors = validate(json.loads(args.corpus.read_text(encoding="utf-8")))
    print("\n".join(errors) if errors else "Fixture hashes and spans are valid")
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()
