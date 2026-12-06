"""The Methods paragraph of the data card: prose a researcher copies into a paper. Code writes it
from the numbers of the run, so no figure comes from a model, no sentence about the sample says more
than the researcher confirmed, and no sentence claims more than the verdict and the claim ceiling
of the pairs allow."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_contract.artifacts import DataCard
from logos_contract.handoff import DatasetSnapshot, Fitness
from logos_contract.words import VERDICT_WORDS

from logos_dataset import record


def _count(n: int | None) -> str:
    return "an undisclosed number of" if n is None else str(n)


def _sample_sentence(attributes: Mapping[str, Any]) -> str:
    """How the rows were drawn, as far as the researcher confirmed it."""
    sampling = attributes.get("sampling")
    larger = attributes.get("larger_set") or "the larger group"
    confirmed = bool(attributes.get("confirmed"))
    if sampling == "self_selected":
        said = (
            "Participants chose to take part, so the sample is self-selected and its results "
            f"describe these participants, not {larger}."
        )
    elif sampling == "convenience":
        said = (
            "Participants were those within reach, so the sample is a convenience sample and "
            f"its results describe these participants, not {larger}."
        )
    elif sampling == "census":
        said = f"The file holds every unit of {larger}."
    elif sampling == "probability":
        said = f"The rows are a random draw from {larger}."
    else:
        return "How the sample was drawn is not known."
    if confirmed:
        return said
    return f"{said} The researcher has not confirmed this: it is the agent's reading."


def paragraph(
    card: DataCard,
    snapshot: DatasetSnapshot,
    fitness: tuple[Fitness, list[str], list[str]] | None,
    accepted_by: str | None,
    attributes: Mapping[str, Any] | None,
) -> str:
    """The Methods paragraph; sentences about what the run has not settled say so."""
    steps = {s.name: s.rows for s in record.row_flow(card, snapshot)}
    sentences = [
        f"The data are {card.title}, a file of {card.n_rows} rows and {card.n_columns} columns "
        f"(SHA-256 {card.source.sha256[:12]}…)."
    ]
    if attributes:
        sentences.append(
            f"The answers are {record.attribute_words(attributes.get('measurement'))}, "
            f"collected at {record.attribute_words(attributes.get('design'))}."
        )
        sentences.append(_sample_sentence(attributes))
    if design := card.design:
        named = [f"{k} {v}" for k, v in design.model_dump().items() if v]
        if named:
            sentences.append(f"The survey design the researcher gave is: {', '.join(named)}.")
    recipe = snapshot.cleaning_recipe
    cleaned = len(recipe.get("steps") or [])
    kept = steps.get("cleaned")
    if not cleaned:
        sentences.append("Cleaning changed no value of the file.")
    else:
        left = f" and left {kept} rows" if kept is not None else ""
        sentences.append(f"Cleaning had {cleaned} step{'s' if cleaned > 1 else ''}{left}.")
    if "complete" in steps:
        sentences.append(
            f"{_count(steps['complete'])} of the {card.n_rows} rows have an answer on every "
            "column of the question."
        )
    if steps.get("population") is not None:
        sentences.append(
            f"The question is about {_count(steps['population'])} rows of the table; "
            f"{_count(steps['population_complete'])} rows of that population have an answer on "
            "every column of the question."
        )
    if steps.get("completers") is not None:
        sentences.append(
            f"{_count(steps['completers'])} rows answered the outcome; a result about it speaks "
            "for the people who answered."
        )
    if card.split:
        parts = [f"{card.split.n_exploration} exploration"]
        parts.append(f"{card.split.n_confirmation} confirmation")
        if card.split.n_reserve:
            parts.append(f"{card.split.n_reserve} reserve")
        sentences.append(
            f"The rows were split once, before any relation between variables was looked at, "
            f"into {', '.join(parts[:-1])} and {parts[-1]} rows (seed {card.split.seed})."
            if card.split.n_exploration
            else f"{card.split.n_confirmation} rows were kept for confirmation "
            f"(seed {card.split.seed})."
        )
    sentences += _verdict_sentences(snapshot.pair_fitness, fitness, accepted_by)
    return " ".join(sentences)


def _verdict_sentences(
    pairs: Sequence[Any],
    fitness: tuple[Fitness, list[str], list[str]] | None,
    accepted_by: str | None,
) -> list[str]:
    if fitness is None:
        return ["Whether the data fit the question has not been judged yet."]
    accepted = (
        f"accepted by the {accepted_by}"
        if accepted_by
        else "has not been accepted by the researcher"
    )
    words = VERDICT_WORDS[fitness[0]]
    out = [f"The data are {words} for the question; the verdict {accepted}."]
    if (ceiling := record.strongest_ceiling(pairs)) is not None:
        out.append(f"The strongest claim they can carry is to {record.CEILING_WORDS[ceiling]}.")
    return out
