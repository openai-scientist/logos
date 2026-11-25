"""The dropout package, its research case and fake reference sources, shared by the tests and the
live run (which runs where pytest is not installed)."""

import json
import re
from pathlib import Path
from urllib.parse import unquote

import httpx
from logos_contract import ResearchCase

from logos_writing.sources import doi_of

FIXTURES = Path(__file__).parents[1] / "fixtures"
PLANTED_DOI = "10.1016/j.compedu.2023.904817"
#: Works whose record carries a later year than the edition the case cites, as a reprint's
#: does: the bootstrap book of 1993 is registered under its 1994 printing.
REPRINTED = {"10.1201/9780429246593": 1994}
#: The abstracts the fake Crossref gives the papers of the literature cards (test doubles).
CARD_ABSTRACTS = {
    "10.1080/21568235.2020.1718520": (
        "We predict student dropout at a German university from administrative exam data. "
        "Decision trees and logistic regression identified most dropouts after the first three "
        "semesters. Predictions from the first semester alone were less accurate."
    ),
}
#: Literature cards as the hypothesis stage gives them (test doubles): one whose findings the
#: abstract of its paper bears out, one whose findings no sentence of it states.
CARDS = {
    "cards": [
        {
            "card_id": "card-kemper",
            "title": "Predicting Student Dropout: A Machine Learning Approach",
            "doi": "10.1080/21568235.2020.1718520",
            "year": 2020,
            "findings": (
                "Decision trees and logistic regression identified most dropouts after the "
                "first three semesters. Predictions from the first semester alone were less "
                "accurate."
            ),
            "hypothesis_ids": ["H1"],
        },
        {
            "card_id": "card-tinto",
            "title": "Dropout from Higher Education: A Theoretical Synthesis of Recent Research",
            "doi": "10.3102/00346543045001089",
            "year": 1975,
            "findings": "Social integration explains dropout better than grades do.",
            "hypothesis_ids": ["H1"],
        },
    ]
}


#: The cards with the gap the hypothesis stage found in them before the study, which its H1
#: narrows (test double).
CARDS_WITH_GAPS = {
    **CARDS,
    "gaps": [
        {
            "gap_id": "G2",
            "text": (
                "Prior studies found that predictions from the first semester alone were less "
                "accurate; none compared first-semester records with enrolment data."
            ),
            "card_ids": ["card-kemper"],
            "hypothesis_ids": ["H1"],
        }
    ],
}


def cards_bytes(gaps: bool = False) -> bytes:
    return json.dumps(CARDS_WITH_GAPS if gaps else CARDS).encode()


def erp_bytes() -> bytes:
    return (FIXTURES / "experiment_result_dropout.json").read_bytes()


def erp_with(**spec) -> bytes:
    """The package with fields of its specification set; a value None removes the field (the
    record then does not say)."""
    doc = json.loads(erp_bytes())
    target = doc["protocol"]["specification"]
    for key, value in spec.items():
        if value is None:
            target.pop(key, None)
        else:
            target[key] = value
    return json.dumps(doc).encode()


def erp_silent_bytes() -> bytes:
    """The package as the experiment first sent it: it does not say how the hyperparameters were
    chosen or where the preprocessing was fitted."""
    return erp_with(tuning=None, preprocessing=None)


def erp_within_ceiling_bytes() -> bytes:
    """The package, whose ceiling every run stays under: 146 flagged of 284 dropouts."""
    return erp_bytes()


#: The ceiling the first build of the package stated: 20% over the dropout rate, fractions and
#: all, which run t18 (146 of 284 dropouts flagged) passes.
FRACTIONAL_CEILING = 0.510908


def erp_above_ceiling_bytes() -> bytes:
    """The package as first built, with the ceiling run t18 passes: a source conflict."""
    doc = json.loads(erp_bytes())
    for m in doc["protocol"]["specification"]["metrics"]:
        if m["metric_id"] == "recall_at_20":
            m["valid_max"] = FRACTIONAL_CEILING
    for d in doc["results"]["descriptives"]:
        if d["descriptive_id"] == "ceiling":
            d["value"] = FRACTIONAL_CEILING
    return json.dumps(doc).encode()


def case_dict() -> dict:
    return json.loads((FIXTURES / "case_dropout.json").read_text(encoding="utf-8"))


def _parts(citation: str) -> tuple[str, int, str]:
    m = re.match(r"(.+?) et al\. \((\d{4})\)\. (.+?)\. (?:doi:|arXiv:|https?://)", citation)
    assert m, citation
    return m[1], int(m[2]), m[3]


def _words(text: str) -> str:
    """The words of ``text`` as the title search of OpenAlex reads them: no punctuation."""
    return " ".join(re.sub(r"[^\w\s'-]|_", " ", text).lower().split())


class FakeSources:
    """Crossref, arXiv and OpenAlex as the case's citations describe them; the planted DOI is
    not registered; DataCite holds the arXiv papers. ``down``: every lookup fails as a network
    error would; ``datacite_down``: only DataCite does."""

    def __init__(self, down: bool = False, datacite_down: bool = False):
        self.down = down
        self.datacite_down = datacite_down
        self.by_doi: dict[str, tuple[str, int, str]] = {}
        self.by_arxiv: dict[str, tuple[str, int, str]] = {}
        self.titles: list[tuple[str, int, str]] = []
        self.requests: list[str] = []
        for ref in ResearchCase.model_validate(case_dict()).references:
            parts = _parts(ref.citation)
            if doi_of(ref.citation):
                self.by_doi[doi_of(ref.citation)] = parts
            elif "arXiv:" in ref.citation:
                self.by_arxiv[ref.citation.rsplit("arXiv:", 1)[1]] = parts
            else:
                self.titles.append(parts)

    def __call__(self, url: str, params: dict[str, str]) -> httpx.Response:
        self.requests.append(url)
        request = httpx.Request("GET", url, params=params)
        if self.down:
            raise httpx.ConnectError("offline", request=request)
        if url.startswith("https://api.crossref.org/works/"):
            doi = unquote(url.removeprefix("https://api.crossref.org/works/"))
            if doi == PLANTED_DOI or doi not in self.by_doi:
                return httpx.Response(404, request=request)
            author, year, title = self.by_doi[doi]
            year = REPRINTED.get(doi, year)
            work = {
                "title": [title],
                "author": [{"family": author, "given": "A."}, {"family": "Second", "given": "B."}],
                "issued": {"date-parts": [[year]]},
                "type": "journal-article",
                "container-title": ["A Journal"],
                "volume": "7",
                "page": "1-10",
                **(
                    {"abstract": f"<jats:p>{CARD_ABSTRACTS[doi]}</jats:p>"}
                    if doi in CARD_ABSTRACTS
                    else {}
                ),
            }
            return httpx.Response(200, json={"message": work}, request=request)
        if url.startswith("https://export.arxiv.org/"):
            author, year, title = self.by_arxiv[params["id_list"]]
            atom = (
                '<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
                f"<id>http://arxiv.org/abs/{params['id_list']}v1</id><title>{title}</title>"
                f"<published>{year}-06-01T00:00:00Z</published>"
                f"<summary>About {title}.</summary>"
                f"<author><name>A. {author}</name></author></entry></feed>"
            )
            return httpx.Response(200, text=atom, request=request)
        if url.startswith("https://api.datacite.org/"):
            if self.datacite_down:
                raise httpx.ReadTimeout("slow", request=request)
            doi = unquote(url.removeprefix("https://api.datacite.org/dois/"))
            arxiv_id = doi.removeprefix("10.48550/arxiv.")
            if arxiv_id not in self.by_arxiv:
                return httpx.Response(404, request=request)
            author, year, title = self.by_arxiv[arxiv_id]
            attributes = {
                "titles": [{"title": title}],
                "creators": [{"familyName": author, "givenName": "A."}],
                "publicationYear": year,
                "publisher": "arXiv",
                "types": {"resourceTypeGeneral": "Preprint"},
                "descriptions": [{"description": f"About {title}.", "descriptionType": "Abstract"}],
            }
            return httpx.Response(200, json={"data": {"attributes": attributes}}, request=request)
        if url == "https://api.crossref.org/works":
            return httpx.Response(200, json={"message": {"items": []}}, request=request)
        if url.startswith("https://api.openalex.org/works/doi:"):
            return httpx.Response(404, request=request)  # no abstract beyond Crossref's
        if url.startswith("https://api.openalex.org/works"):
            results = [
                {
                    "display_name": title,
                    "publication_year": year,
                    "type": "article",
                    "authorships": [{"author": {"display_name": f"A. {author}"}}],
                    "primary_location": {"source": {"display_name": "Proceedings"}},
                    "biblio": {},
                }
                for author, year, title in self.titles
                if _words(title) in _words(params["filter"])
            ]
            return httpx.Response(200, json={"results": results}, request=request)
        return httpx.Response(404, request=request)


# ---------- fixtures built from the dropout package ----------
# Each changes the dropout package in one stated way, so a test reads what differs.
LEAK = [{"step": "standardization of the numeric columns", "fitted_on": "the full dataset"}]


def f1_leak_bytes() -> bytes:
    """The record says a preprocessing step was fitted on the whole data, test part included."""
    return erp_with(preprocessing=LEAK)


def _null(value: float, spread: float) -> tuple[float, float, float]:
    return value, value - spread, value + spread


def f3_null_bytes() -> bytes:
    """Every planned comparison is small, its interval across zero: no hypothesis is shown."""
    doc = json.loads(erp_bytes())
    planned = {"A1": 0.004, "A2": -0.002, "A3": 0.001}
    for c in doc["results"]["comparisons"]:
        if c["comparison_id"] in planned or c["analysis_id"] in planned:
            est, lo, hi = _null(planned.get(c["comparison_id"], 0.003), 0.015)
            c.update(estimate=est, ci_low=lo, ci_high=hi)
            if c.get("per_seed"):
                c["per_seed"] = [est + d for d in (-0.01, 0.006, 0.0, 0.004, -0.002)]
    for dev in doc["protocol"]["deviations"]:
        for r in (dev.get("check") or {}).get("results", []):
            est, lo, hi = _null(planned.get(r["analysis_id"], 0.002), 0.016)
            r.update(estimate=est, ci_low=lo, ci_high=hi)
    for f in doc["figures"]:
        for row in f["rows"]:
            if row.get("comparison_id") in planned:
                est, lo, hi = _null(planned[row["comparison_id"]], 0.015)
                row.update(estimate=est, ci_low=lo, ci_high=hi)
    return json.dumps(doc).encode()


def f4_failed_run_bytes() -> bytes:
    """One planned run failed and is reported as failed, never dropped."""
    doc = json.loads(erp_bytes())
    run = doc["execution"]["runs"][-1]
    run.update(status="failed", status_reason="Out of memory while fitting")
    for a in doc["execution"]["attempts"]:
        if a["run_id"] == run["run_id"]:
            a["exit_reason"] = "out_of_memory"
    for o in doc["results"]["observations"]:
        if o["run_id"] == run["run_id"]:
            o.update(status="failed", value=None)
    for f in doc["figures"]:
        f["rows"] = [r for r in f["rows"] if r.get("run_id") != run["run_id"]]
        f["source_ids"] = [s for s in f["source_ids"] if not s.startswith(run["run_id"] + ".")]
    doc["results"]["failures"] = [
        {
            "failure_id": "FL1",
            "run_id": run["run_id"],
            "attempt_id": next(
                a["attempt_id"]
                for a in doc["execution"]["attempts"]
                if a["run_id"] == run["run_id"]
            ),
            "category": "resource",
            "detail": "Out of memory while fitting",
            "handling": "kept_as_failed",
        }
    ]
    return json.dumps(doc).encode()


def f5_minimal_bytes() -> bytes:
    """Only what a package must hold: no figures, deviations, checks, flags or added analyses."""
    doc = json.loads(erp_bytes())
    added = {a["analysis_id"] for a in doc["results"]["added_analyses"]}
    doc["figures"] = []
    doc["protocol"]["deviations"] = []
    doc["results"]["checks"] = []
    doc["results"]["flags"] = []
    doc["results"]["added_analyses"] = []
    doc["results"]["descriptives"] = [
        d
        for d in doc["results"]["descriptives"]
        if d["descriptive_id"] not in added and d.get("analysis_id") not in added
    ]
    doc["results"]["comparisons"] = [
        c for c in doc["results"]["comparisons"] if c["analysis_id"] not in added
    ]
    doc["artifacts"] = [a for a in doc["artifacts"] if not a.get("deviation_id")]
    doc["quality"]["gates"] = [
        {
            **g,
            "evidence_refs": [
                r for r in g["evidence_refs"] if r not in {"D1", "independence", "same-split"}
            ],
        }
        for g in doc["quality"]["gates"]
    ]
    # With no deviation, nothing the record says names one.
    for g in doc["quality"]["gates"]:
        if "D1" in (g.get("rationale") or ""):
            g["rationale"] = "The code was checked against the plan"
    doc["quality"]["assurance"]["conditions"] = [
        c for c in doc["quality"]["assurance"]["conditions"] if "D1" not in c
    ]
    return json.dumps(doc).encode()


def f2_regression_bytes() -> bytes:
    """The same study as a regression: each model predicts the grade at the end of the first
    year; RMSE and MAE, lower better; no classes, no ceiling, no flagging."""
    doc = json.loads(f5_minimal_bytes())
    text = json.dumps(doc)
    text = text.replace("recall_at_20", "rmse").replace('"auroc"', '"mae"')
    text = text.replace(".auroc", ".mae").replace("-auroc", "-mae")
    doc = json.loads(text)
    spec = doc["protocol"]["specification"]
    spec["task"] = "regression"
    spec["question"] = (
        "At the end of a student's first semester, how well can the grade at the end of the first "
        "year be predicted, and do first-semester results add to what is known at enrolment?"
    )
    spec["objective"] = (
        "Give the tutoring team each January the students whose year grade is predicted lowest"
    )
    spec["outcome"] = {"definition": "The grade average at the end of the first year, 0-20 scale"}
    spec["metrics"] = [
        {
            **m,
            "metric_id": "rmse",
            "name": "RMSE",
            "unit": "grade points",
            "direction": "lower",
            "definition": "Root mean squared error of the predicted year grade",
            "valid_min": 0,
            "valid_max": None,
        }
        if m["metric_id"] == "rmse"
        else {
            **m,
            "metric_id": "mae",
            "name": "MAE",
            "unit": "grade points",
            "direction": "lower",
            "definition": "Mean absolute error of the predicted year grade",
            "valid_min": 0,
            "valid_max": None,
        }
        for m in spec["metrics"]
        if m["metric_id"] in ("rmse", "mae")
    ]
    for h in spec["hypotheses"]:
        h["statement"] = h["statement"].replace("higher recall at 20% flagged", "lower RMSE")
        h["metric_ids"] = [x for x in h["metric_ids"] if x in ("rmse", "mae")] or ["rmse"]
    for a in spec["analyses"]:
        if a.get("decision"):
            a["decision"] = {
                **a["decision"],
                "direction": "less",
                "min_effect": 0.1 if a["decision"].get("min_effect") else None,
            }
        a["estimand"] = a["estimand"].replace("recall at 20% flagged", "RMSE")
    spec["decision_rule"] = (
        "H1 is supported if the interval lies below 0 and the estimate is at most -0.1 grade points"
    )
    res = doc["results"]
    res["observations"] = [o for o in res["observations"] if o["metric_id"] in ("rmse", "mae")]
    for o in res["observations"]:
        if o["value"] is not None:
            o["value"] = round(
                (2.6 - 2 * o["value"]) if o["metric_id"] == "rmse" else (1.9 - (o["value"] - 0.7)),
                4,
            )
    res["descriptives"] = [
        d
        for d in res["descriptives"]
        if d["descriptive_id"] != "ceiling" and (d.get("metric_id") in ("rmse", "mae"))
    ]
    for d in res["descriptives"]:
        d["value"] = (
            round(2.6 - 2 * d["value"], 4)
            if d["metric_id"] == "rmse"
            else round(1.9 - (d["value"] - 0.7), 4)
        )
        d["unit"] = "grade points"
    for c in res["comparisons"]:
        lo, hi = c["ci_low"], c["ci_high"]
        c["estimate"] = round(-2 * c["estimate"], 6)
        c["ci_low"], c["ci_high"] = (
            (round(-2 * hi, 6), round(-2 * lo, 6)) if lo is not None else (None, None)
        )
        if c.get("per_seed"):
            c["per_seed"] = [round(-2 * v, 6) for v in c["per_seed"]]
    for data in doc["provenance"]["data"]:
        data["classes"] = {}
        data["facts"] = {k: v for k, v in data["facts"].items() if "dropout" not in k}
    for s in doc["design"]["randomization"]["splits"]:
        s["facts"] = {k: v for k, v in s["facts"].items() if "dropout" not in k}
    for g in doc["quality"]["gates"]:
        g["evidence_refs"] = [r for r in g["evidence_refs"] if r != "ceiling"]
    return json.dumps(doc).encode()


def bank_metrics() -> list[dict]:
    """The metric entries of the Writing Bank release the tests hold (2026.11.12)."""
    import gzip

    release = json.loads(
        gzip.decompress((FIXTURES / "writing_bank" / "release-2026.11.12.json.gz").read_bytes())
    )
    return list((release.get("collections") or {}).get("metrics") or [])
