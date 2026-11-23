"""The words of each question the researcher meets in the execution stage."""

from logos_engine.harness import Checkpoint

CHECKPOINTS: dict[str, Checkpoint] = {
    "execution.unseal": Checkpoint(
        idea=(
            "Analysis comes before seeing the results, so the choices cannot bend toward a "
            "wanted answer. This is called blind analysis (MacCoun and Perlmutter, 2015)."
        ),
        decides="Code opens the results of the locked analysis once every confirmatory result is "
        "posted and named; no researcher click stands between.",
        why="Code has already computed every result from the locked plan and kept them sealed, so "
        "no one chose the analysis after seeing a number. The lock was the decision.",
        if_approved="Code judges each hypothesis by the rules of the plan, grades it and runs the "
        "check on the validation source. After this the agent may explore.",
        risk="Once the results are open, you cannot go back to not having seen them.",
    ),
    "execution.investigate": Checkpoint(
        idea=(
            "A blind review looks at the data before the results are opened, without splitting "
            "the outcome by the groups being compared (ICH E9, section 7.1)."
        ),
        decides="Run one blind check of the data before the results are opened.",
        why="A problem with the data, such as groups that do not overlap or a scale that does "
        "not hold together, is best seen while no result can bend the reading.",
        if_approved="Code runs the check on the confirmation rows. It reads the outcome only on "
        "its own, never by group, and keeps the answer in the investigation report.",
        risk="A check shows facts about the data only; it says nothing about the result.",
        header="Investigate",
    ),
    "execution.record_finding": Checkpoint(
        decides="Record what a blind check shows.",
        why="A finding names the condition of the plan it bears on, so it can be traced.",
        if_approved="Code files the finding: within the plan when the plan registered a rule for "
        "it, otherwise a limitation that the results will carry.",
        risk="A limitation stays with the results; it does not change them.",
        header="Finding",
    ),
    "execution.amend": Checkpoint(
        decides="Approve a change of the plan before the results are opened.",
        why="A blind check found a problem the plan has no rule for.",
        if_approved="Code computes the analysis again under the change and seals it beside the "
        "result of the locked plan, which stays as it is. Once the results are opened the "
        "changed analysis is the main result and the locked one is shown as a sensitivity "
        "analysis; the change is recorded as made before the results were opened.",
        risk="A change of a locked plan weakens it, even before the results are seen. Refuse it "
        "and the problem stays a limitation.",
        header="Amendment",
    ),
    "execution.rerun": Checkpoint(
        decides="Compute again an analysis that failed before the results were opened.",
        why="A program that failed has no result, and the plan expects one.",
        if_approved="Code runs the program again from the locked plan and posts the result.",
        risk="A program that fails again leaves a gap. A result that was already posted is never "
        "replaced.",
    ),
    "execution.explore": Checkpoint(
        decides="Look for subgroups where the effect differs.",
        why="An effect can differ between groups, and a surprise can point to a new question.",
        if_approved="Code fits the effect in each group and compares it with the noise it would "
        "show by chance. The result is only a lead, never a verdict.",
        risk="The more groups you look at, the more likely one looks special by chance alone.",
    ),
    "execution.propose_candidate": Checkpoint(
        decides="Decide what to do with a surprising subgroup finding: put it forward as a "
        "candidate or set it aside.",
        why="A candidate is a finding that is worth a stricter test.",
        if_approved="The decision and the reason are recorded. A candidate is tested later on "
        "rows that were kept in reserve, or on the validation source.",
        risk="Setting aside a real finding loses it, and a candidate can still be chance.",
    ),
    "execution.confirm_candidate": Checkpoint(
        decides="Test the candidate findings that have not been tested.",
        why="A subgroup finding counts only if it survives a test on data that did not suggest it.",
        if_approved="Code tests each candidate on the reserve rows, then on the validation "
        "source, and corrects the result for the many candidates a run may have. Code sets "
        "the tier.",
        risk="A candidate that fails stays a lead. One that passes is still a finding from "
        "exploring, not a confirmed result.",
    ),
    "execution.post_hoc": Checkpoint(
        decides="Run a variant of a main analysis after the results are open.",
        why="You may want to see how the result changes with other covariates or another "
        "population.",
        if_approved="Code runs the variant on the confirmation rows. It is labelled post hoc, "
        "which means chosen after seeing results, and it never changes a verdict.",
        risk="A variant picked after seeing the results can be bent toward a wanted answer. Read "
        "it as a lead only.",
    ),
    "execution.interpret": Checkpoint(
        decides="Write the competing explanations of each main result.",
        why="A result can have several explanations besides the one you hoped for. Naming them, "
        "with the test that tells them apart, shows what to check before you believe it.",
        if_approved="One model call writes the explanations, and code checks that each one cites "
        "records of the run and holds no number of its own. If a check still fails after one "
        "retry, the failure is kept as a finding and no explanation is stored.",
        risk="The explanations are the model's reading, not a result. They change no verdict, "
        "grade or next step.",
    ),
    "execution.redesign": Checkpoint(
        decides="Test a changed design of a main analysis on the rows kept in reserve.",
        why="After the results are open you may see a better way to ask the same question. The "
        "reserve rows are the only rows no one has looked at.",
        if_approved="Code runs the changed design once on the reserve rows and corrects the "
        "result for every test that the reserve rows may see. It gets a tier like a candidate. "
        "It is a lead, never a confirmatory verdict.",
        risk="The reserve rows are used up by this test, and the run may redesign only as often "
        "as the settings allow. A weak design cannot be tried again on fresh rows.",
    ),
    "execution.accept_claim": Checkpoint(
        decides="Accept the final claim of a hypothesis, in a sentence of your own.",
        why="The result is open and read. Only you can say that you understand what it shows and "
        "what it does not, so the claim is not final until you accept it.",
        if_approved="Code stores your sentence beside the claim, with your name as the one who "
        "accepted it. It changes no verdict, grade or assessment.",
        risk="A claim you accept is recorded as yours. If you reject it, the agent may propose "
        "it again after your note; a claim you never accept stays open in the report, and the "
        "run still ends.",
        header="Final claim",
    ),
    "execution.deviate": Checkpoint(
        decides="Record a departure from the locked plan.",
        why="A plan that changes silently cannot be trusted. A recorded departure keeps the "
        "study honest.",
        if_approved="The departure and its reason are recorded and kept with the results.",
        risk="A departure made after the results are open can favour a wanted answer.",
    ),
}
