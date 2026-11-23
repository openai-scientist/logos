"""The words of each question the researcher meets in the hypothesis stage."""

from logos_engine.harness import Checkpoint
from logos_engine.harness.requests import checkpoint_words
from logos_engine.i18n import add_words

CHECKPOINTS: dict[str, Checkpoint] = {
    "hypothesis.draft_protocol": Checkpoint(
        decides="Write the plan for the literature review: the question, what counts as a match "
        "and where to search.",
        why="A written plan keeps the search honest. You can show later why a paper was kept or "
        "left out.",
        if_approved="The plan is saved as a new version. You can change it until it is locked.",
        risk="Criteria that are too narrow or too wide leave out useful papers or let in weak "
        "ones.",
    ),
    "hypothesis.accept_protocol": Checkpoint(
        decides="Lock the plan for the literature review.",
        why="The search and the screening start only from a locked plan, so the plan cannot be "
        "bent to fit the papers found.",
        if_approved="The latest version is locked and the search can start. A later change is "
        "recorded as an amendment.",
        risk="If the plan has a weakness, every search and screening step that follows "
        "inherits it.",
    ),
    "hypothesis.search": Checkpoint(
        decides="Run a search of the literature with the search strings of the locked plan.",
        why="The papers it finds are the evidence the hypotheses are built on.",
        if_approved="New papers are added as records. The search log and the counts are updated.",
        risk="The strings can miss relevant papers, and a gap in the search becomes a gap in the "
        "evidence.",
    ),
    "hypothesis.screen": Checkpoint(
        decides="Screen papers against the rules of the locked plan.",
        why="Screening decides which papers count as evidence and which are left out.",
        if_approved="Each paper is marked as included, or as excluded with a reason. Code keeps "
        "the counts.",
        risk="A paper wrongly excluded is lost from the evidence, and one wrongly included "
        "adds noise.",
    ),
    "hypothesis.extract_cards": Checkpoint(
        decides="Fill an evidence card from the abstract of each included paper.",
        why="A card holds what a paper found, in a quote you can check, so later claims point back "
        "to the source.",
        if_approved="A model writes a card for each included paper that has none. Code checks that "
        "each quote is in the abstract.",
        risk="A card reads only the abstract, so it can miss details that the full paper gives.",
    ),
    "hypothesis.appraise": Checkpoint(
        decides="Judge the quality of the evidence cards.",
        why="A weak study should count for less than a strong one.",
        if_approved="A model rates the design, the risk of bias and how well the population "
        "matches yours, for each card that has no rating.",
        risk="A rating from an abstract can be too kind or too harsh to a study.",
    ),
    "hypothesis.build_map": Checkpoint(
        decides="Build the map of the evidence.",
        why="The map shows which exposures and outcomes have studies and where there are gaps.",
        if_approved="Code counts the cards by topic and finds the gaps. It can be run again.",
        risk="A map built on few or weak cards can show a gap that is only a gap in your search.",
    ),
    "hypothesis.write_brief": Checkpoint(
        decides="Write what the studies say about each pair: the third factors that drive both, "
        "the expected direction and the cards to cite.",
        why="The table cannot tell which other columns cause both the exposure and the outcome. "
        "The studies can, and the design stage reads this as its starting point.",
        if_approved="Each factor and direction is recorded with the studies it rests on. Code "
        "adds the size of the effect when a study reports one it can convert.",
        risk="A factor read wrongly from a study can lead the design to adjust for the wrong "
        "column. You can overrule each one.",
    ),
    "hypothesis.dictionary_columns": Checkpoint(
        decides="List the columns of the data dictionary.",
        why="The names, types, time axes and roles of the columns guide which exposures and "
        "outcomes a hypothesis names.",
        if_approved="The list is read from the data dictionary. Nothing is changed.",
        risk="None beyond the cost of reading; no data row is shown.",
    ),
    "hypothesis.state_claim": Checkpoint(
        decides="State the claim you want tested, or skip and let the review propose the claims.",
        why="A claim you fix before the review is a confirmatory test. The review adds the claims "
        "it finds in the literature beside yours.",
        if_approved="Your claim joins the review as the first hypothesis, in your name. No step "
        "removes it.",
        risk="A column that is a key, is measured after the outcome or repeats the outcome makes "
        "a weak claim. The checks show this, and the claim stays until you choose otherwise.",
        otherwise="Skip: the review proposes the claims itself and records that you stated none.",
        yours=True,
    ),
    "hypothesis.record_claim": Checkpoint(
        decides="Store the claim you stated as a hypothesis.",
        why="The claim enters the review with the same fields as every hypothesis, written by "
        "code from your answer.",
        if_approved="The claim is saved as the first hypothesis. Code checks it like any other "
        "and lists each check it fails as a known gap.",
        risk="A claim with no supporting paper fails the checks that need one. It is kept and "
        "the gap is shown.",
    ),
    "hypothesis.select_gaps": Checkpoint(
        decides="Choose which gaps in the literature the hypotheses will address.",
        why="Hypotheses are proposed only for the gaps you choose, so this choice sets what the "
        "study can say.",
        if_approved="The gaps you name are kept, and each one is explained in six sentences. A "
        "claim you stated and an outcome you approved always have their own gap.",
        risk="A gap that looks open only because the search was narrow can lead to a study that "
        "repeats known work.",
        otherwise="Take every gap your question asks about, or the top-ranked gap when it names "
        "none, and the run records that you did not confirm it.",
    ),
    "hypothesis.record_gaps": Checkpoint(
        decides="Store the gaps you chose and explain each one.",
        why="The explanation of a gap shows what is known, what is missing and what a result "
        "would mean, so a claim can be traced back to it.",
        if_approved="Code stores your choice. A model writes the explanation, and code checks "
        "its citations, its columns and its results.",
        risk="An explanation that fails a check is kept and shown as a known gap of the stage.",
    ),
    "hypothesis.propose": Checkpoint(
        decides="Propose a hypothesis on one cell of the evidence map.",
        why="A hypothesis is a claim that your data can test. It must rest on the cards.",
        if_approved="The hypothesis is saved. Code sets its id, its type and the range of "
        "effect that earlier studies suggest.",
        risk="A hypothesis can sound plausible but rest on thin evidence or on columns that "
        "measure something else.",
    ),
    "hypothesis.check_prior_art": Checkpoint(
        decides="Search for a paper that already tests this hypothesis.",
        why="If a paper already tests it in the same population, your study is a replication.",
        if_approved="Code searches the literature. A paper that is confirmed marks the hypothesis "
        "as a replication. The hypothesis stays.",
        risk="The search can miss a paper, or find one that does not really test the same thing.",
    ),
    "hypothesis.ask_again": Checkpoint(
        decides="Ask you again a question this run answered with your answer from an earlier run.",
        why="Your earlier answer was used so you were not asked twice; you said to change it.",
        if_approved="Code forgets the earlier answer and asks you, showing what you said before.",
        risk="A changed claim or choice of gaps can change the hypotheses the agent proposed.",
    ),
    "hypothesis.confirm_covariate_roles": Checkpoint(
        decides="Say what each third column is to the exposure and the outcome.",
        why="The design adjusts for a column only on a role you stand behind. A role nobody "
        "confirmed is a proposal, and a conflict between readings is yours to settle.",
        if_approved="Each role you confirm or state is recorded as yours, with its sources. A "
        "role you leave stays a proposal.",
        risk="A column called a common cause that is a step between the two hides part of the "
        "effect when the design adjusts for it.",
    ),
    "hypothesis.add_rival": Checkpoint(
        decides="Add a rival explanation of a hypothesis, in the words it was given.",
        why="A rival named before the results are seen can be tested fairly against them later. "
        "A rival you typed is recorded as yours; one the agent adds is recorded as the agent's.",
        if_approved="The rival is recorded with who wrote it, travels with the hypotheses and "
        "joins the rivals of the plan.",
        risk="A rival that names no column of the table stays a stated limit; the table cannot "
        "tell it from the hypothesis.",
    ),
    "hypothesis.select_set": Checkpoint(
        idea=(
            "A claim fixed in advance is a confirmatory test; a claim found while looking at "
            "the data is exploratory and counts for less (Wagenmakers et al., 2012)."
        ),
        decides="Choose which hypotheses go on to experiment design, and which one is primary.",
        why="Only the chosen hypotheses are designed and tested. The primary one carries the "
        "main claim of the study.",
        if_approved="The set is handed to the next stage. A claim you stated is always in it, "
        "even when it fails a check that the question shows.",
        risk="A choice made because a result looks promising, or one that is too wide, weakens "
        "what the study can claim.",
        header="Hypotheses",
    ),
}

#: What each checkpoint's request is done by, as a phrase after "đã xong bởi".
_LABELS_VI = {
    "hypothesis.draft_protocol": "viết kế hoạch tổng quan tài liệu",
    "hypothesis.accept_protocol": "khóa kế hoạch tổng quan tài liệu",
    "hypothesis.search": "tìm thêm bài trong tài liệu theo kế hoạch đã khóa",
    "hypothesis.screen": "sàng các bài theo quy tắc của kế hoạch đã khóa",
    "hypothesis.extract_cards": "điền thẻ bằng chứng từ tóm tắt của mỗi bài được chọn",
    "hypothesis.appraise": "đánh giá chất lượng của các thẻ bằng chứng",
    "hypothesis.build_map": "dựng bản đồ bằng chứng",
    "hypothesis.write_brief": "viết điều các nghiên cứu nói về từng cặp biến",
    "hypothesis.dictionary_columns": "liệt kê các cột của từ điển dữ liệu",
    "hypothesis.state_claim": "ghi lại điều khẳng định bạn muốn kiểm định",
    "hypothesis.record_claim": "lưu điều khẳng định bạn nêu thành một giả thuyết",
    "hypothesis.select_gaps": "chọn khoảng trống tài liệu mà các giả thuyết sẽ giải quyết",
    "hypothesis.record_gaps": "lưu và giải thích các khoảng trống bạn đã chọn",
    "hypothesis.propose": "đề xuất một giả thuyết trên một ô của bản đồ bằng chứng",
    "hypothesis.check_prior_art": "tìm bài đã kiểm định giả thuyết này",
    "hypothesis.ask_again": "hỏi lại bạn một câu đã trả lời ở lần chạy trước",
    "hypothesis.confirm_covariate_roles": "nói mỗi cột thứ ba là gì với yếu tố và kết quả",
    "hypothesis.add_rival": "thêm một giải thích đối lập của giả thuyết",
    "hypothesis.select_set": "chọn các giả thuyết đi tiếp sang thiết kế thí nghiệm",
}
_english = checkpoint_words(CHECKPOINTS)
add_words("vi", labels={_english(action): said for action, said in _LABELS_VI.items()})
