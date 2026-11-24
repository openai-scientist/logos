def test_a_model_that_ranks_no_one_has_its_use_bounded_by_the_flags_on_its_results():
    from types import SimpleNamespace as S

    from logos_writing.journal import homes_of, use_bounds

    def st(sid, type_, keys=(), links=(), obligations=()):
        return S(
            statement_id=sid,
            type=type_,
            keys=list(keys),
            links_from=list(links),
            obligations=list(obligations),
        )

    statements = {
        "C1": st("C1", "conclusion", keys=["A1", "A1.ci"]),
        "IMP1": st("IMP1", "implication", links=["C1"]),
        "LIM-F-forecast": st(
            "LIM-F-forecast", "limitation", ["A1"], obligations=["flag-F-forecast"]
        ),
        "LIM-F-other": st("LIM-F-other", "limitation", ["A9"], obligations=["flag-F-other"]),
        "LIM-condition-1": st("LIM-condition-1", "limitation", obligations=["condition-1"]),
    }
    bounds = use_bounds(statements)
    assert bounds == ("LIM-F-forecast",)
    assert homes_of("LIM-F-forecast", "limitation", True, bounds)[0] == "discussion"
    # A model that ranks people is bounded by its standard statements of use and, as any other,
    # by what the record flags on the results its implication rests on (flags raised after a
    # student had stopped attending): the standard statements never stand in for the flag.
    people = {**statements, "LIB-use-1": st("LIB-use-1", "limitation")}
    assert use_bounds(people) == ("LIB-use-1", "LIM-F-forecast")


def test_a_conclusion_said_in_words_is_bounded_by_the_flags_on_the_findings_it_is_drawn_from():
    # The conclusion prints no value; the finding it rests on does, and its flag bounds the use.
    from types import SimpleNamespace as S

    from logos_writing.journal import use_bounds

    def st(sid, type_, keys=(), links=(), obligations=()):
        return S(
            statement_id=sid,
            type=type_,
            keys=list(keys),
            links_from=list(links),
            obligations=list(obligations),
        )

    statements = {
        "F1": st("F1", "finding", keys=["A1", "A1.ci", "H1.verdict"]),
        "C1": st("C1", "conclusion", keys=["H1.verdict"], links=["F1"]),
        "IMP1": st("IMP1", "implication", links=["C1"]),
        "LIM-F-forecast": st(
            "LIM-F-forecast", "limitation", ["A1"], obligations=["flag-F-forecast"]
        ),
        "LIM-F-other": st("LIM-F-other", "limitation", ["A9"], obligations=["flag-F-other"]),
    }
    assert use_bounds(statements) == ("LIM-F-forecast",)


def test_a_deviation_that_changed_no_verdict_is_said_in_the_methods_not_the_limitations():
    from logos_contract.artifacts import ExperimentResultPackage

    from logos_writing.evidence import build_evidence
    from logos_writing.journal import homes_of, settled_deviations

    from .support.data import erp_bytes

    pkg = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes())).pkg
    # v118's D1 was told in the Methods, then in the Results and again in the Limitations,
    # although its rerun as planned left every verdict as it was.
    settled = settled_deviations(pkg)
    assert settled == {"LIM-D1"}
    assert homes_of("LIM-D1", "limitation", True, (), settled) == ["methods"]
    assert homes_of("LIM-ceiling", "limitation", True, (), settled) == ["limitations"]
    # A rerun that changed a verdict, or no rerun at all, leaves it a limit.
    for check in (None, {"verdicts_unchanged": False}):
        dev = pkg.protocol.deviations[0]
        changed = dev.model_copy(
            update={
                "check": None
                if check is None
                else dev.check.model_copy(update={"verdicts_unchanged": False})
            }
        )
        other = pkg.model_copy(
            update={"protocol": pkg.protocol.model_copy(update={"deviations": [changed]})}
        )
        assert settled_deviations(other) == set()


def test_a_deviation_of_an_analysis_that_decides_no_hypothesis_is_said_in_the_methods_only():
    from logos_contract.artifacts import ExperimentResultPackage

    from logos_writing.evidence import build_evidence
    from logos_writing.journal import deviation_analyses, homes_of, settled_deviations
    from logos_writing.verbalize import methods_section

    from .support.data import erp_bytes

    pkg = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes())).pkg
    dev = pkg.protocol.deviations[0]

    def with_dev(**update):
        changed = dev.model_copy(update={"check": None, **update})
        return pkg.model_copy(
            update={"protocol": pkg.protocol.model_copy(update={"deviations": [changed]})}
        )

    # v120's D1: a resample of an exploratory analysis, with no rerun; told in the Methods and
    # again in the Limitations, although no verdict rests on that analysis.
    exploratory = with_dev(
        description="a resample that drew no student in a course left the A4 interval undefined",
        planned="the course bootstrap of A1 over the courses",
    )
    (changed,) = exploratory.protocol.deviations
    # Its plan names the analysis the affected one is taken from; what went wrong names A4.
    assert deviation_analyses(exploratory, changed) == {"A4"}
    settled = settled_deviations(exploratory)
    assert settled == {"LIM-D1"}
    assert homes_of("LIM-D1", "limitation", True, (), settled) == ["methods"]
    methods = " ".join(
        s.text for p in methods_section(build_evidence(exploratory)) for s in p.sentences
    )
    assert "No verdict rests on A4, an exploratory analysis, so none changes" in methods
    # One that touches a confirmatory analysis, or names none, stays a limit.
    for description in ("the A1 interval was left undefined", "a resample failed"):
        assert settled_deviations(with_dev(description=description)) == set()


def test_a_flag_a_condition_of_the_evidence_says_again_is_said_in_the_limitations_with_it():
    # v120: the flag (observed weather where only a forecast is known) was said in the
    # implication's paragraph, and the condition "observed weather stands in for forecast
    # weather" in the Limitations: one limit in two paragraphs. The Limitations state it once,
    # with the condition; the implication keeps its own condition.
    from types import SimpleNamespace as S

    from logos_writing.journal import homes_of, stated_as_limit, use_bounds

    def st(sid, type_, text="", keys=(), links=(), obligations=(), hypothesis_id=None):
        return S(
            statement_id=sid,
            type=type_,
            text=text,
            keys=list(keys),
            links_from=list(links),
            obligations=list(obligations),
            hypothesis_id=hypothesis_id,
        )

    flag = st(
        "LIM-F-forecast",
        "limitation",
        "The model uses observed weather, although a planner knows only a forecast; the "
        "difference is an upper bound.",
        ["A1"],
        obligations=["flag-F-forecast"],
    )
    statements = {
        "C1": st("C1", "conclusion", keys=["A1", "A1.ci"]),
        "IMP1": st("IMP1", "implication", links=["C1"]),
        "LIM-F-forecast": flag,
        "LIM-condition-2": st(
            "LIM-condition-2",
            "limitation",
            "Observed weather is used as a stand-in for forecast weather.",
            obligations=["condition-2"],
        ),
    }
    assert stated_as_limit(statements) == {"LIM-F-forecast"}
    bounds = use_bounds(statements)
    assert bounds == ()
    assert homes_of("LIM-F-forecast", "limitation", True, bounds) == ["limitations"]
    # A condition of another limit leaves the flag with the implication.
    statements["LIM-condition-2"] = st(
        "LIM-condition-2",
        "limitation",
        "The evaluation covers one system in one city.",
        obligations=["condition-2"],
    )
    assert use_bounds(statements) == ("LIM-F-forecast",)
