"""The reporting checklist: STROBE (von Elm et al. 2007) for observational studies and its RECORD
extension for routinely collected data (Benchimol et al. 2015).

Every item ends in one status: ``mapped`` to a manuscript anchor, ``awaiting_author`` with what
only the authors know, or ``not_applicable`` with the reason code found in the inputs. An item
the code-written sections satisfy maps to the anchor of that section. An item the Scribe
satisfies maps to the first of its sections that holds ``{{point:<item id>}}``; until then it is
``missing`` and the checklist item of the contract is red. Item texts follow the cross-sectional
wording of the STROBE checklist."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel

STROBE = "STROBE statement (von Elm et al., Lancet 2007; doi:10.1016/S0140-6736(07)61602-X)"
RECORD = "RECORD statement (Benchimol et al., PLoS Medicine 2015; doi:10.1371/journal.pmed.1001885)"

Status = Literal["mapped", "awaiting_author", "not_applicable", "missing"]


class Row(BaseModel):
    id: str  # S1a ... S22, R1.1 ... R22.1
    standard: Literal["STROBE", "RECORD"]
    section: str  # the part of a paper the item belongs to
    text: str
    status: Status
    anchor: str = ""
    reason: str = ""


@dataclass(frozen=True)
class Facts:
    """What the checklist needs to know about the study, from the inputs."""

    design: str  # the source design, e.g. cross_section
    linked: bool  # records of two databases joined at person level
    has_flow_figure: bool
    has_subgroup_search: bool
    categorised: bool  # a continuous variable was cut into groups
    relative_measures: bool  # an estimate is a risk or odds ratio
    has_unadjusted: bool  # a robustness fork without covariates
    has_descriptives: bool  # participant characteristics released by the bundle
    collection_dates: bool  # recruitment or collection dates are recorded


@dataclass(frozen=True)
class Item:
    id: str
    standard: Literal["STROBE", "RECORD"]
    section: str
    text: str
    #: ``("code", anchor)``, ``("scribe", (section ids...))``, ``("author", reason)`` or
    #: ``("rule", fn)`` where ``fn(facts)`` gives ``(status, anchor_or_reason)``.
    how: tuple[str, Any]


def _rule(fn: Callable[[Facts], tuple[Status, str]]) -> tuple[str, Any]:
    return ("rule", fn)


def _linkage(facts: Facts) -> tuple[Status, str]:
    if facts.linked:
        return ("mapped", "methods.access")
    return (
        "not_applicable",
        "no records of two databases were linked; a validation source, "
        "when there is one, was analysed on its own",
    )


def _cross_sectional(reason: str) -> Callable[[Facts], tuple[Status, str]]:
    def fn(facts: Facts) -> tuple[Status, str]:
        if facts.design == "cross_section":
            return ("not_applicable", reason)
        return ("awaiting_author", "this engine words the item only for cross-sectional data")

    return fn


ITEMS: tuple[Item, ...] = (
    Item(
        "S1a",
        "STROBE",
        "Title and abstract",
        "Indicate the study's design with a commonly used term in the title or the abstract.",
        ("scribe", ("title", "abstract")),
    ),
    Item(
        "S1b",
        "STROBE",
        "Title and abstract",
        "Provide in the abstract an informative and balanced summary of what was done and what "
        "was found.",
        ("scribe", ("abstract",)),
    ),
    Item(
        "R1.1",
        "RECORD",
        "Title and abstract",
        "The type of data used should be specified in the title or abstract. When possible, the "
        "name of the databases used should be included.",
        ("scribe", ("title", "abstract")),
    ),
    Item(
        "R1.2",
        "RECORD",
        "Title and abstract",
        "If applicable, the geographic region and timeframe within which the study took place "
        "should be reported in the title or abstract.",
        ("scribe", ("title", "abstract")),
    ),
    Item(
        "R1.3",
        "RECORD",
        "Title and abstract",
        "If linkage between databases was conducted for the study, this should be clearly "
        "stated in the title or abstract.",
        _rule(_linkage),
    ),
    Item(
        "S2",
        "STROBE",
        "Introduction",
        "Explain the scientific background and rationale for the investigation being reported.",
        ("scribe", ("introduction",)),
    ),
    Item(
        "S3",
        "STROBE",
        "Introduction",
        "State specific objectives, including any prespecified hypotheses.",
        ("scribe", ("introduction",)),
    ),
    Item(
        "S4",
        "STROBE",
        "Methods",
        "Present key elements of study design early in the paper.",
        ("code", "methods.design"),
    ),
    Item(
        "S5",
        "STROBE",
        "Methods",
        "Describe the setting, locations, and relevant dates, including periods of recruitment, "
        "exposure, follow-up, and data collection.",
        _rule(
            lambda f: (
                ("mapped", "methods.setting")
                if f.collection_dates
                else (
                    "awaiting_author",
                    "the dataset snapshot records the survey edition but no "
                    "recruitment or collection dates; the setting section states what is recorded",
                )
            )
        ),
    ),
    Item(
        "S6a",
        "STROBE",
        "Methods",
        "Give the eligibility criteria, and the sources and methods of selection of participants.",
        ("code", "methods.participants"),
    ),
    Item(
        "S6b",
        "STROBE",
        "Methods",
        "For matched studies, give matching criteria and the number of exposed and unexposed.",
        _rule(lambda f: ("not_applicable", "the study is not matched")),
    ),
    Item(
        "R6.1",
        "RECORD",
        "Methods",
        "The methods of study population selection (such as codes or algorithms used to "
        "identify subjects) should be listed in detail. If this is not possible, an explanation "
        "should be provided.",
        ("code", "methods.participants"),
    ),
    Item(
        "R6.2",
        "RECORD",
        "Methods",
        "Any validation studies of the codes or algorithms used to select the population should "
        "be referenced. If validation was conducted for this study and not published elsewhere, "
        "detailed methods and results should be provided.",
        ("code", "methods.participants"),
    ),
    Item(
        "R6.3",
        "RECORD",
        "Methods",
        "If the study involved linkage of databases, consider use of a flow diagram or other "
        "graphical display to demonstrate the data linkage process, including the number of "
        "individuals with linked data at each stage.",
        _rule(_linkage),
    ),
    Item(
        "S7",
        "STROBE",
        "Methods",
        "Clearly define all outcomes, exposures, predictors, potential confounders, and effect "
        "modifiers. Give diagnostic criteria, if applicable.",
        ("code", "methods.variables"),
    ),
    Item(
        "R7.1",
        "RECORD",
        "Methods",
        "A complete list of codes and algorithms used to classify exposures, outcomes, "
        "confounders, and effect modifiers should be provided. If these cannot be reported, an "
        "explanation should be provided.",
        ("code", "supplement.variables"),
    ),
    Item(
        "S8",
        "STROBE",
        "Methods",
        "For each variable of interest, give sources of data and details of methods of "
        "assessment (measurement). Describe comparability of assessment methods if there is "
        "more than one group.",
        ("code", "methods.measurement"),
    ),
    Item(
        "S9",
        "STROBE",
        "Methods",
        "Describe any efforts to address potential sources of bias.",
        ("code", "methods.bias"),
    ),
    Item(
        "S10",
        "STROBE",
        "Methods",
        "Explain how the study size was arrived at.",
        ("code", "methods.size"),
    ),
    Item(
        "S11",
        "STROBE",
        "Methods",
        "Explain how quantitative variables were handled in the analyses. If applicable, "
        "describe which groupings were chosen and why.",
        ("code", "methods.quantitative"),
    ),
    Item(
        "S12a",
        "STROBE",
        "Methods",
        "Describe all statistical methods, including those used to control for confounding.",
        ("code", "methods.statistics"),
    ),
    Item(
        "S12b",
        "STROBE",
        "Methods",
        "Describe any methods used to examine subgroups and interactions.",
        _rule(
            lambda f: (
                ("mapped", "methods.subgroups")
                if f.has_subgroup_search
                else ("not_applicable", "no subgroup or interaction analysis was run")
            )
        ),
    ),
    Item(
        "S12c",
        "STROBE",
        "Methods",
        "Explain how missing data were addressed.",
        ("code", "methods.missing"),
    ),
    Item(
        "S12d",
        "STROBE",
        "Methods",
        "If applicable, describe analytical methods taking account of sampling strategy.",
        ("code", "methods.sampling"),
    ),
    Item(
        "S12e",
        "STROBE",
        "Methods",
        "Describe any sensitivity analyses.",
        ("code", "methods.sensitivity"),
    ),
    Item(
        "R12.1",
        "RECORD",
        "Methods",
        "Authors should describe the extent to which the investigators had access to the "
        "database population used to create the study population.",
        ("code", "methods.access"),
    ),
    Item(
        "R12.2",
        "RECORD",
        "Methods",
        "Authors should provide information on the data cleaning methods used in the study.",
        ("code", "methods.cleaning"),
    ),
    Item(
        "R12.3",
        "RECORD",
        "Methods",
        "State whether the study included person-level, institutional-level, or other data "
        "linkage across two or more databases. The methods of linkage and methods of linkage "
        "quality evaluation should be provided.",
        _rule(_linkage),
    ),
    Item(
        "S13a",
        "STROBE",
        "Results",
        "Report numbers of individuals at each stage of study, e.g. numbers potentially "
        "eligible, examined for eligibility, confirmed eligible, included in the study, and "
        "analysed.",
        ("code", "results.participants"),
    ),
    Item(
        "S13b",
        "STROBE",
        "Results",
        "Give reasons for non-participation at each stage.",
        ("code", "results.participants"),
    ),
    Item(
        "S13c",
        "STROBE",
        "Results",
        "Consider use of a flow diagram.",
        _rule(
            lambda f: (
                ("mapped", "results.participants")
                if f.has_flow_figure
                else ("not_applicable", "the bundle holds no participant flow")
            )
        ),
    ),
    Item(
        "R13.1",
        "RECORD",
        "Results",
        "Describe in detail the selection of the persons included in the study, including "
        "filtering based on data quality, data availability and linkage.",
        ("code", "results.participants"),
    ),
    Item(
        "S14a",
        "STROBE",
        "Results",
        "Give characteristics of study participants (e.g. demographic, clinical, social) and "
        "information on exposures and potential confounders.",
        _rule(
            lambda f: (
                ("mapped", "results.descriptive")
                if f.has_descriptives
                else (
                    "awaiting_author",
                    "the evidence bundle releases no participant characteristics by "
                    "exposure group; the execution stage did not compute them",
                )
            )
        ),
    ),
    Item(
        "S14b",
        "STROBE",
        "Results",
        "Indicate number of participants with missing data for each variable of interest.",
        ("code", "results.descriptive"),
    ),
    Item(
        "S14c",
        "STROBE",
        "Results",
        "Summarise follow-up time (cohort studies).",
        _rule(_cross_sectional("a cross-sectional study has no follow-up")),
    ),
    Item(
        "S15",
        "STROBE",
        "Results",
        "Report numbers of outcome events or summary measures.",
        ("code", "results.main"),
    ),
    Item(
        "S16a",
        "STROBE",
        "Results",
        "Give unadjusted estimates and, if applicable, confounder-adjusted estimates and their "
        "precision (e.g. 95% confidence interval). Make clear which confounders were adjusted "
        "for and why they were included.",
        _rule(
            lambda f: (
                ("mapped", "results.main")
                if f.has_unadjusted
                else (
                    "awaiting_author",
                    "the plan has no estimate without adjustment; the adjusted "
                    "estimates are in the results",
                )
            )
        ),
    ),
    Item(
        "S16b",
        "STROBE",
        "Results",
        "Report category boundaries when continuous variables were categorized.",
        _rule(
            lambda f: (
                ("mapped", "methods.quantitative")
                if f.categorised
                else ("not_applicable", "no continuous variable was cut into categories")
            )
        ),
    ),
    Item(
        "S16c",
        "STROBE",
        "Results",
        "If relevant, consider translating estimates of relative risk into absolute risk for a "
        "meaningful time period.",
        _rule(
            lambda f: (
                ("awaiting_author", "absolute risks need a baseline risk the bundle does not hold")
                if f.relative_measures
                else ("not_applicable", "no estimate is a relative risk")
            )
        ),
    ),
    Item(
        "S17",
        "STROBE",
        "Results",
        "Report other analyses done, e.g. analyses of subgroups and interactions, and "
        "sensitivity analyses.",
        ("code", "results.other"),
    ),
    Item(
        "S18",
        "STROBE",
        "Discussion",
        "Summarise key results with reference to study objectives.",
        ("scribe", ("discussion.key",)),
    ),
    Item(
        "S19",
        "STROBE",
        "Discussion",
        "Discuss limitations of the study, taking into account sources of potential bias or "
        "imprecision. Discuss both direction and magnitude of any potential bias.",
        ("scribe", ("discussion.limitations",)),
    ),
    Item(
        "R19.1",
        "RECORD",
        "Discussion",
        "Discuss the implications of using data that were not created or collected to answer "
        "the specific research question(s). Include discussion of misclassification bias, "
        "unmeasured confounding, missing data, and changing eligibility over time.",
        ("scribe", ("discussion.limitations",)),
    ),
    Item(
        "S20",
        "STROBE",
        "Discussion",
        "Give a cautious overall interpretation of results considering objectives, limitations, "
        "multiplicity of analyses, results from similar studies, and other relevant evidence.",
        ("scribe", ("discussion.interpretation",)),
    ),
    Item(
        "S21",
        "STROBE",
        "Discussion",
        "Discuss the generalisability (external validity) of the study results.",
        ("scribe", ("discussion.generalisability",)),
    ),
    Item(
        "S22",
        "STROBE",
        "Other information",
        "Give the source of funding and the role of the funders for the present study and, if "
        "applicable, for the original study on which the present article is based.",
        ("author", "funding and the role of the funders are known only to the authors"),
    ),
    Item(
        "R22.1",
        "RECORD",
        "Other information",
        "Authors should provide information on how to access any supplemental information such "
        "as the study protocol, raw data, or programming code.",
        ("code", "reproducibility"),
    ),
)

#: Items a Scribe section must cover, by section id.
SCRIBE_POINTS: dict[str, list[str]] = {}
for _item in ITEMS:
    if _item.how[0] == "scribe":
        for _section in _item.how[1]:
            SCRIBE_POINTS.setdefault(_section, []).append(_item.id)


def rows(facts: Facts, points: Mapping[str, set[str]], anchors: set[str]) -> list[Row]:
    """The checklist of a manuscript. ``points`` gives the point ids each Scribe section holds;
    ``anchors`` the anchors of the manuscript's blocks. A code anchor that the manuscript lacks
    makes its item ``missing``."""
    found: list[Row] = []
    for item in ITEMS:
        kind, value = item.how
        base = {
            "id": item.id,
            "standard": item.standard,
            "section": item.section,
            "text": item.text,
        }
        if kind == "code":
            if value in anchors:
                found.append(Row(**base, status="mapped", anchor=value))
            else:
                found.append(Row(**base, status="missing", reason=f"no section {value}"))
        elif kind == "scribe":
            where = next((s for s in value if item.id in points.get(s, set())), None)
            if where:
                found.append(Row(**base, status="mapped", anchor=where))
            else:
                found.append(
                    Row(
                        **base,
                        status="missing",
                        reason=(
                            f"no sentence of {' or '.join(value)} holds {{{{point:{item.id}}}}}"
                        ),
                    )
                )
        elif kind == "author":
            found.append(Row(**base, status="awaiting_author", anchor="declarations", reason=value))
        else:
            status, detail = value(facts)
            if status == "mapped":
                if detail in anchors:
                    found.append(Row(**base, status="mapped", anchor=detail))
                else:
                    found.append(Row(**base, status="missing", reason=f"no section {detail}"))
            else:
                found.append(Row(**base, status=status, reason=detail))
    return found
