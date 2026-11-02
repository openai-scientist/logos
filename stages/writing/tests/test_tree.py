from logos_writing.blueprint import Skeleton, Slot
from logos_writing.steps.contracts import edit_paragraphs, edit_sentences, group_term_problems
from logos_writing.tree import argument_role, build_tree, contracts_in, pattern_of, shape_of


def _paragraph(pid, slot, roles, statements, moves=("answer",)):
    return {
        "section_id": pid.rsplit("-", 1)[0],
        "paragraph_id": pid,
        "job": "j",
        "moves": list(moves),
        "sentences": [
            {"role": r, "statements": s, "keys": [], "cites": []}
            for r, s in zip(roles, statements, strict=True)
        ],
        "slot": slot,
        "risk": 2,
    }


SECTIONS = [
    {"section_id": "introduction", "statements": ["BG1", "Q1"], "exhibits": []},
    {"section_id": "methods", "statements": [], "exhibits": []},
    {"section_id": "discussion", "statements": ["C1", "F1"], "exhibits": ["tab:main"]},
]
PLANNED = {
    "introduction": [
        _paragraph("introduction-1", "context", ["topic"], [["BG1"]], ["territory"]),
        _paragraph(
            "introduction-2",
            "prior studies",
            ["topic", "placeholder", "consequence"],
            [["Q1"], [], []],
            ["niche"],
        ),
    ],
    "discussion": [
        _paragraph("discussion-1", "answer", ["topic", "evidence"], [["C1"], ["F1"]]),
        _paragraph(
            "discussion-2",
            None,
            ["topic", "evidence", "further_research", "summary"],
            [["F1"], [], ["H3"], ["C1"]],
            ["implications"],
        ),
    ],
}


def _tree():
    skeletons = {"discussion": Skeleton("discussion", [Slot("answer", ["answer"], ["C1"])])}
    return build_tree("ERP v1", 2, 1, SECTIONS, PLANNED, skeletons, ("methods",))


def test_the_tree_holds_every_section_and_each_paragraph_with_its_sentences():
    tree = _tree()
    assert [(s.uid, s.template, s.written_by) for s in tree.sections] == [
        ("sec-1", "introduction", "model"),
        ("sec-2", "methods", "code"),
        ("sec-3", "discussion", "model"),
    ]
    assert tree.sections[2].anchors == ["C1", "F1", "tab:main"]
    assert tree.sections[2].slots[0]["slot"] == "answer"
    uids = [p.uid for _, p in tree.paragraphs()]
    assert uids == ["par-1", "par-2", "par-3", "par-4"]
    # The tree gives back the contracts the draft is written from, unchanged.
    flat = contracts_in(tree)
    assert [p["paragraph_id"] for p in flat] == [
        "introduction-1",
        "introduction-2",
        "discussion-1",
        "discussion-2",
    ]
    assert flat[2]["sentences"][1] == {
        "role": "evidence",
        "statements": ["F1"],
        "keys": [],
        "cites": [],
    }


def test_the_authors_paragraph_is_theirs_and_its_placeholder_sentence_too():
    _, p = _tree().paragraphs()[1]
    assert (p.pattern, p.state, p.ocar) == ("PP02-N", "author", "challenge")
    assert [x.origin for x in p.sentences] == ["model", "author", "model"]


def test_only_a_paragraph_where_the_story_resolves_builds_to_its_point():
    paragraphs = [p for _, p in _tree().paragraphs()]
    # The opening of the Introduction is point-first when its first sentence makes the point.
    assert paragraphs[0].shape == "TS-D" and paragraphs[0].ocar == "opening"
    # The Discussion's last paragraph builds to its summary, after the research it leaves open.
    assert paragraphs[3].shape == "LDR" and paragraphs[3].point == "C1"
    # A middle paragraph never puts its point last, however it ends.
    assert shape_of("discussion", 0, 3, False, ["topic", "summary"]) == "TS-D"
    assert shape_of("results", 1, 3, False, ["topic", "evidence"]) == "LD"
    # A paragraph that turns from one group of hypotheses to the next may.
    assert shape_of("results", 2, 4, True, ["topic", "summary"]) == "LDR"


def test_patterns_follow_the_slot_then_the_section_then_the_move():
    assert pattern_of("results", "hypothesis H2", ["hypotheses"]) == "PP10"
    assert pattern_of("limitations", None, ["scope"]) == "PP13"
    assert pattern_of("discussion", None, ["comparison"]) == "PP11"
    assert pattern_of("discussion", None, ["strengths"]) == "PP15"


def test_a_warrant_first_paragraph_builds_to_the_claim_its_warrant_licenses():
    slot = Slot("reason H1", ["answer"], ["W-C1", "F1"], together=True, opens="W-C1", closes="C1")
    skeletons = {"discussion": Skeleton("discussion", [Slot("answer", ["answer"], ["C1"]), slot])}
    planned = {
        "discussion": [
            _paragraph("discussion-1", "answer", ["topic"], [["C1"]]),
            _paragraph(
                "discussion-2",
                "reason H1",
                ["topic", "evidence", "summary"],
                [["W-C1"], ["F1"], ["C1"]],
            ),
            _paragraph("discussion-3", None, ["topic"], [["IMP1"]], ["implications"]),
        ]
    }
    tree = build_tree("ERP v1", 2, 1, SECTIONS, planned, skeletons, ("methods",))
    [_, warranted, _] = [p for s, p in tree.paragraphs() if s.template == "discussion"]
    assert warranted.pattern == "PP12-W" and warranted.shape == "LDR"
    assert warranted.point == "C1" and warranted.argument_role == "warrant"


def test_a_paragraph_that_does_nothing_for_the_argument_has_no_role():
    assert argument_role("methods", "PP12", [], [], False) == "method"
    assert argument_role("discussion", "PP15", ["acknowledgment"], [], False) == "acknowledgment"
    assert argument_role("discussion", "PP12", ["limitation"], [], False) == "limitation"
    assert argument_role("results", "PP12", [], ["A1"], False) == "evidence"
    assert argument_role("discussion", "PP11-N", [], [], True) == "background"
    assert argument_role("discussion", "PP12", [], [], False) is None


def test_each_hypothesis_group_has_a_term_of_its_own_and_two_groups_do_not_share_it():
    sections = [{"section_id": "results", "statements": ["F1", "F2", "F4"], "exhibits": []}]
    planned = {
        "results": [
            _paragraph("results-1", "hypothesis H1", ["topic"], [["F1"]], ["hypotheses"]),
            _paragraph("results-2", "hypothesis H2", ["topic"], [["F2"]], ["hypotheses"]),
            _paragraph("results-3", "hypothesis H4", ["topic"], [["F4"]], ["hypotheses"]),
        ]
    }
    tree = build_tree("ERP v1", 2, 1, sections, planned, {}, ())
    texts = {
        "F1": "Gradient boosting on enrolment data gained recall.",
        "F2": "Gradient boosting on enrolment data showed no gain for lower grades.",
        "F4": "Recall at 20% flagged was the measure.",
    }
    terms = ["gradient boosting on enrolment data", "recall at 20% flagged"]
    told = group_term_problems(tree, texts, terms, ["recall at 20% flagged"])
    assert told == [
        "results-3: no term of its own beyond the key terms",
        "results-2: the same terms as results-1; the two may repeat each other",
    ]
    written = {
        "results-1": "Gradient boosting on enrolment data gained recall.",
        "results-2": "For lower grades, recall at 20% flagged did not change.",
        "results-3": "Logistic regression and gradient boosting on enrolment data were close.",
    }
    told = group_term_problems(tree, {}, terms, ["recall at 20% flagged"], written=written)
    assert told == [
        "results-2: no term of its own beyond the key terms",
        "results-3: the same terms as results-1; the two may repeat each other",
    ]


def test_a_key_term_named_in_another_case_is_never_a_group_s_own_term():
    sections = [{"section_id": "results", "statements": ["F1"], "exhibits": []}]
    planned = {
        "results": [_paragraph("results-1", "hypothesis H1", ["topic"], [["F1"]], ["hypotheses"])]
    }
    tree = build_tree("ERP v1", 2, 1, sections, planned, {}, ())
    texts = {"F1": "Recall at 20% flagged rose."}
    told = group_term_problems(tree, texts, ["recall at 20% flagged"], ["Recall at 20% flagged"])
    assert told == ["results-1: no term of its own beyond the key terms"]


def test_every_paragraph_is_planned_with_a_key_term_and_opens_on_what_the_one_before_argued():
    sections = [{"section_id": "results", "statements": ["F1", "F2", "N1"], "exhibits": []}]
    planned = {
        "results": [
            _paragraph(
                "results-1",
                "hypothesis H1",
                ["topic", "evidence"],
                [["F1"], []],
                ["hypotheses"],
            ),
            _paragraph("results-2", "hypothesis H2", ["topic"], [["F2"]], ["hypotheses"]),
            _paragraph("results-3", None, ["topic"], [["N1"]], ["hypotheses"]),
        ]
    }
    texts = {
        "F1": "Recall at 20% flagged rose with first-semester results.",
        "F2": "Recall at 20% flagged did not differ by admission grade.",
        "N1": "The splits were stratified by outcome.",
    }
    key_terms = ["Recall at 20% flagged", "first-semester results"]
    tree = build_tree("ERP v1", 2, 1, sections, planned, {}, (), texts=texts, key_terms=key_terms)
    p1, p2, p3 = tree.sections[0].paragraphs
    assert p1.key_term == p2.key_term == "Recall at 20% flagged"
    # A paragraph whose statements name no key term is given its section's most used one.
    assert p3.key_term == "Recall at 20% flagged"
    assert [u.placement for u in p3.sentences[0].terms] == ["remind"]
    # The last sentence of results-1 carries nothing: the link is to the one that argues.
    assert p2.link_in == "Recall at 20% flagged"
    assert p3.link_in == "Recall at 20% flagged"


HYPOTHESES = {
    "H1": "GB-ES1 was hypothesised to exceed GB-E in recall among the 20% flagged by at least "
    "0.05.",
    "H2": "The gain was hypothesised to be larger below than above the training-part median "
    "admission grade.",
    "H4": "GB-E was hypothesised to exceed LR-E in recall at 20% flagged using the same inputs.",
}


def test_a_hypothesis_s_own_words_are_those_no_other_hypothesis_uses():
    from logos_writing.tree import group_terms

    def own(h):
        others = [t for k, t in HYPOTHESES.items() if k != h]
        return group_terms(HYPOTHESES[h], others, ["Recall at 20% flagged"])

    assert own("H1")[0] == "GB-ES1"
    assert own("H2")[0] == "median admission grade"
    assert own("H4")[0] == "LR-E"


def test_a_hypothesis_s_own_words_never_run_into_a_clause():
    from logos_writing.tree import group_terms

    h2 = (
        "The gain in H1 is larger for students whose admission grade is below the training-part "
        "median."
    )
    others = [
        "GB-ES1 has higher recall at 20% flagged than GB-E by at least 0.05.",
        "GB-E has higher recall at 20% flagged than LR-E on the same inputs.",
    ]
    terms = group_terms(h2, others, ["Recall at 20% flagged", "admission grade"])
    assert "students whose" not in terms and terms[0] == "training-part median"


def test_a_hypothesis_s_own_words_never_start_with_a_word_that_only_relates_them():
    from logos_writing.tree import group_terms

    # The run's own wording of H2 and the others.
    h2 = (
        "H2 predicted that the gain in H1 would be larger among students whose admission grade "
        "was below the training-part median."
    )
    others = [
        "H1 predicted that GB-ES1 would improve recall at 20% flagged over GB-E by at least 0.05.",
        "H4 predicted that GB-E would have higher recall at 20% flagged than LR-E on the same "
        "inputs.",
    ]
    terms = group_terms(h2, others, ["Recall at 20% flagged", "enrolment data"])
    assert terms[0] == "admission grade" and "among students" not in terms


def test_each_hypothesis_group_is_planned_with_its_own_words_and_written_with_them():
    sections = [{"section_id": "results", "statements": ["F1", "F2", "F3"], "exhibits": []}]
    planned = {
        "results": [
            _paragraph("results-1", "hypothesis H1", ["topic"], [["F1"]], ["hypotheses"]),
            _paragraph("results-2", "hypothesis H2", ["topic"], [["F2"]], ["hypotheses"]),
            _paragraph("results-3", "hypothesis H4", ["topic"], [["F3"]], ["hypotheses"]),
        ]
    }
    texts = {
        **HYPOTHESES,
        "F1": "GB-ES1 exceeded GB-E in recall at 20% flagged.",
        "F2": "The below-minus-above difference in gain was small.",
        "F3": "The GB-E-minus-LR-E recall difference was small.",
    }
    key = ["Recall at 20% flagged"]
    tree = build_tree("ERP v1", 2, 1, sections, planned, {}, (), texts=texts, key_terms=key)
    assert [p.group_term for p in tree.sections[0].paragraphs] == [
        "GB-ES1",
        "median admission grade",
        "LR-E",
    ]
    # Planned, each group has words of its own, though F2 does not say them yet.
    assert group_term_problems(tree, texts, [], key) == []
    written = {
        "results-1": "GB-ES1 exceeded GB-E in recall at 20% flagged.",
        "results-2": "The gain did not differ clearly by the median admission grade.",
        "results-3": "Recall at 20% flagged did not differ clearly between the two models.",
    }
    told = group_term_problems(tree, texts, [], key, written=written)
    assert told == ["results-3: no term of its own beyond the key terms"]


def _plan(sid, n, *statements):
    return {
        "section_id": sid,
        "paragraph_id": f"{sid}-{n}",
        "job": "j",
        "moves": ["answer"],
        "sentences": [
            {"role": "topic", "statements": [x], "keys": [], "cites": []} for x in statements
        ],
        "obligations": [],
        "needs": [],
    }


def test_the_researcher_edits_the_paragraphs_and_only_the_plan_changes():
    out = [
        _plan("discussion", 1, "C1"),
        _plan("discussion", 2, "F1"),
        _plan("discussion", 3, "IMP1"),
    ]
    other = [_plan("discussion", 1, "C1"), _plan("discussion", 2, "F2")]
    params = {
        "choice": {"discussion-2": "A"},
        "edits": [
            {"op": "move", "paragraph": "discussion-3", "after": None},
            {"op": "add", "after": "discussion-1", "statements": ["F4"]},
            {"op": "bind", "paragraph": "discussion-1", "keys": ["tab:main"]},
            {"op": "unbind", "paragraph": "discussion-2", "statements": ["F2"]},
            {"op": "remove", "paragraph": "discussion-9"},
        ],
    }
    edited, touched, refused = edit_paragraphs(out, params, {"A": (other, [], None)})
    assert touched == {"discussion"}
    assert refused == ["remove: no paragraph discussion-9"]
    said = [[x for s in p["sentences"] for x in s["statements"] + s["keys"]] for p in edited]
    assert said == [["IMP1"], ["C1", "tab:main"], ["F4"], []]
    assert [p["paragraph_id"] for p in edited] == [f"discussion-{n}" for n in range(1, 5)]
    assert out[1]["sentences"][0]["statements"] == ["F1"]  # the plan shown is left as it was


def test_a_hard_word_policy_is_never_set_aside_for_a_sentence():
    tree = _tree()
    uid = tree.sections[0].paragraphs[0].sentences[0].uid
    hard = next(p["name"] for p in tree.policies if p["kind"] == "H")
    soft = next(p["name"] for p in tree.policies if p["kind"] != "H")
    edited, refused = edit_sentences(
        tree,
        {
            "edits": [
                {"op": "detach", "sentence": uid, "policy": soft},
                {"op": "detach", "sentence": uid, "policy": hard},
            ]
        },
    )
    assert edited.version == tree.version + 1
    assert edited.sections[0].paragraphs[0].sentences[0].detached == [soft]
    assert refused and "never set aside" in refused[0]


def test_a_paragraph_that_carries_nothing_is_told_to_the_planner_as_the_tree_scores_it():
    from logos_writing.paper import ParagraphContract, SentencePlan
    from logos_writing.tree import idle_problems, paragraph_role

    def contract(pid: str, statements: list[str]) -> ParagraphContract:
        return ParagraphContract(
            paragraph_id=pid,
            job="Say what the list means for the tutoring team.",
            moves=["implications"],
            sentences=[
                SentencePlan(role="topic", statements=statements),
                SentencePlan(role="qualification"),
            ],
        )

    types = {"IMP1": "implication"}
    idle, argued = contract("discussion-7", []), contract("discussion-6", ["IMP1"])
    told = idle_problems("discussion", [idle, argued], {}, None, types)
    assert len(told) == 1 and told[0].startswith("paragraph discussion-7 does nothing")
    # The planner is told exactly what the tree records.
    assert paragraph_role("discussion", idle, None, None, types) is None
    assert paragraph_role("discussion", argued, None, None, types) == "significance"
