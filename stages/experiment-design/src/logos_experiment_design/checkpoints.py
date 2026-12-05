"""The words of each question the researcher meets in the experiment design stage."""

from typing import Any

from logos_engine.harness import Checkpoint, current_workspace
from logos_engine.harness.checkpoint import worded

from logos_experiment_design.checkpoint_words_vi import vi_frame
from logos_experiment_design.workspace import exploring

CHECKPOINTS: dict[str, Checkpoint] = {
    "experiment_design.ask_comparison": Checkpoint(
        decides="Say, for each hypothesis, whom you want to compare with whom.",
        why="Only you know which comparison answers your question. Code turns your answer into "
        "the exact question the analysis answers.",
        if_approved="Your answer is saved. If you do not know, the agent's own proposal stays.",
        risk="If you do not know, the proposal of the agent decides whom is compared with whom.",
    ),
    "experiment_design.set_dag": Checkpoint(
        decides="Draw the causal diagram of a causal hypothesis and name what to adjust for.",
        why="The diagram says which variables must be held fixed to separate the effect from "
        "other causes.",
        if_approved="The diagram and the adjustment set are saved. The analysis must then adjust "
        "for exactly that set.",
        risk="A missing arrow or a wrong adjustment set leaves a bias in the result, and the "
        "analysis cannot see it.",
    ),
    "experiment_design.show_levels": Checkpoint(
        decides="Show the category labels of some columns, with counts.",
        why="A program must name a category, such as a reference group, and the data dictionary "
        "does not list them.",
        if_approved="The data host releases the labels and counts of the rows outside the "
        "confirmation part. Categories held by few rows are merged and not shown.",
        risk="Labels and counts leave the data host. They can hint at who is in a small group.",
    ),
    "experiment_design.variable_rows": Checkpoint(
        decides="Look up the dictionary rows of some columns.",
        why="The meaning, type and unit of a column guide how a program uses it.",
        if_approved="The rows are read from the data dictionary. Nothing is changed.",
        risk="None beyond the cost of reading; no data row is shown.",
    ),
    "experiment_design.set_aside": Checkpoint(
        decides="Leave a hypothesis out of the plan because its program cannot run.",
        why="The program of this hypothesis did not compute on the stand-in data, even after a "
        "repair. Without this step it would stop the lock of every other hypothesis.",
        if_approved="The hypothesis is recorded as set aside, with the reason, and the plan goes "
        "on with the others. If it was the primary, the first hypothesis left becomes the "
        "primary and the lock question says so.",
        risk="A hypothesis you wanted to test is not in the plan. Reply no and type what to "
        "change if you would rather change its program or the question.",
    ),
    "experiment_design.set_external_validation": Checkpoint(
        decides="Pair the variables of a hypothesis with the columns of the validation source.",
        why="A second source can check whether the result also holds elsewhere, but only if the "
        "columns measure the same things.",
        if_approved="The pairing is saved. The validation runs after the main result.",
        risk="A pair that measures different things makes the validation mean little.",
    ),
    "experiment_design.run_diagnosis": Checkpoint(
        decides="Test whether each program can find an effect of the planted size.",
        why="A program that cannot recover a known effect, or that flags effects that are not "
        "there, should be fixed before the plan is locked.",
        if_approved="Code runs the programs on a stand-in built only from released summaries, "
        "not from your rows. It can take minutes.",
        risk="A stand-in is only an approximation of your data, so a good diagnosis does not "
        "guarantee a good result.",
        header="Diagnosis",
    ),
    "experiment_design.confirm_timing": Checkpoint(
        idea=(
            "A column that the exposure changed is part of its effect, not a confounder. "
            "Adjusting for it hides that effect (Hernan and Robins, 2020)."
        ),
        decides="Say, for a few columns, whether the exposure could have changed them.",
        why="The data cannot tell a column that came first from one the exposure changed. Only "
        "you, the data file or a codebook can say which came first.",
        if_approved="The plan records your answer for each column. A column the exposure could "
        "have changed leaves the adjustment; one that came first joins it.",
        risk="If you do not know, code keeps its default, adds a comparison for that column and "
        "the plan says the timing is not confirmed. A column related to the exposure that no one "
        "placed holds the claim at an association at most, and the extra comparison can lower "
        "how well the result is supported.",
    ),
    "experiment_design.record_prior_knowledge": Checkpoint(
        idea=(
            "Making up or tuning a hypothesis after seeing the results is called HARKing. It "
            "makes a chance result look planned (Kerr, 1998). Saying what you have seen lets "
            "a reader judge this."
        ),
        decides="Say what you have already seen of this data.",
        why="What you saw before the plan can bear on the analysis. Reviewers of the study need to "
        "know it, and only you can say it.",
        if_approved="You are asked once, in your own words. Your reply is written in the plan.",
        risk="If you leave it out, the plan says the prior knowledge is not recorded, and a reader "
        "cannot rule out that the analysis followed what you had seen.",
    ),
    "experiment_design.record_student_forecasts": Checkpoint(
        decides="Say how likely you think it is that the data will support each hypothesis.",
        why="A guess written down before any result can be compared with the result later. The "
        "gap between your guess and the result is worth a sentence in the discussion.",
        if_approved="You are asked once for each hypothesis. Your guesses are saved with the lock. "
        "They change no verdict and no step.",
        risk="None beyond a guess that turns out wrong. You can skip, and then no forecast of "
        "yours is kept.",
    ),
    "experiment_design.add_rival": Checkpoint(
        decides="Add a rival explanation of a hypothesis to the plan, in the words it was given.",
        why="A rival named before the results are seen can be tested fairly against them later. "
        "A rival you typed is recorded as yours; one the agent adds is recorded as the agent's.",
        if_approved="The rival is recorded with who wrote it and joins the rivals of the plan. "
        "The design that tells it from the hypothesis is made with set_fork and locked with "
        "the plan.",
        risk="A rival that names a column the design adjusts for is already closed; one that "
        "names none stays a stated limit.",
    ),
    "experiment_design.ask_margin": Checkpoint(
        idea=(
            "A difference can be real and still too small to matter. The smallest effect of "
            "interest is the size below which a reader would not act (Lakens, 2017)."
        ),
        decides="Say the smallest effect of one hypothesis that would matter.",
        why="The data cannot say what size matters. Only you can, and the result is read "
        "against that size.",
        if_approved="Code writes the decision rule with your value and builds the design of "
        "that hypothesis again.",
        risk="A value picked to get a result makes the verdict meaningless. Without a value the "
        "result says a direction only.",
        otherwise="The plan says no smallest effect that matters was set.",
        header="Margin",
    ),
    "experiment_design.set_margin": Checkpoint(
        idea=(
            "A difference can be real and still too small to matter. The smallest effect of "
            "interest is the size below which a reader would not act (Lakens, 2017)."
        ),
        decides="Set the smallest effect that matters of each hypothesis, as the agent's proposal.",
        why="The result is read against that size. The agent grounds it in the scale of the "
        "outcome, the field's convention or the literature, never in an estimate.",
        if_approved="Each size is recorded as the agent's, with its reason, and the design is "
        "built again. You read all of them at the lock and change any one there.",
        risk="A size you would not choose reads a different verdict; change it at the lock, or say "
        "you do not know and the result is read at each size the plan lists.",
        otherwise="The plan says no smallest effect that matters was set.",
        header="Margin",
    ),
    "experiment_design.set_comparison": Checkpoint(
        idea=(
            "The sign of a difference between two groups depends on which group is subtracted "
            "from which."
        ),
        decides="Say which group the hypothesis is about and which group it is compared with.",
        why="The predicted sign is tested in this order: the wrong order reads a real effect "
        "as its opposite.",
        if_approved="Code builds the design again in this order.",
        risk="An order read wrongly from the hypothesis turns the verdict around; the plan "
        "states the order and the reason.",
        otherwise="The design keeps the larger group as the reference and the plan says nobody "
        "chose the order.",
        header="Comparison",
    ),
    "experiment_design.set_adjustment": Checkpoint(
        idea=(
            "The columns a design holds fixed decide which other explanations it rules out; a "
            "column left out leaves its explanation open."
        ),
        decides="Set the columns the plan of one hypothesis adjusts for, with a reason.",
        why="A design that cannot compute gives no answer at all, and a step on the way that "
        "is held fixed hides part of the effect.",
        if_approved="Code builds the design again with these columns and writes the reason in "
        "the plan.",
        risk="A set chosen because its estimate looks best is a forking path; the reason and "
        "every design tried are listed in the plan.",
        otherwise="The plan keeps the adjustment code built.",
        header="Adjustment",
    ),
    "experiment_design.set_population": Checkpoint(
        idea=(
            "A result speaks for the rows it was computed on; a question about some people is "
            "answered only on their rows."
        ),
        decides="Set the rows one hypothesis is tested on, with a reason.",
        why="Computed on every row, the result speaks for people the question did not name.",
        if_approved="Code builds the design again on these rows, and every computation of it, up "
        "to the confirmation run, reads them.",
        risk="Rows chosen because the estimate looks better on them are a forking path; the "
        "rows, the counts kept and left out and the reason are in the lock question.",
        otherwise="The design reads every row, and the plan says the question named fewer.",
        header="Population",
    ),
    "experiment_design.set_negative_control": Checkpoint(
        idea=(
            "A column the exposure cannot change should show no relation to it; a relation there "
            "points to a bias the main result shares."
        ),
        decides="Choose the negative control of one hypothesis, or say why none exists.",
        why="Without one, a bias in the design has no check of its own.",
        if_approved="The execution stage runs the design of the plan with the control as its "
        "outcome, on the same rows.",
        risk="A control the exposure does change raises a false alarm; code refuses the columns "
        "it can tell are not controls.",
        otherwise="The plan has no negative control and says so.",
        header="Neg. control",
    ),
    "experiment_design.ask_researcher": Checkpoint(
        idea=(
            "Some decisions of a design are the researcher's and no fixed question asks them: who "
            "counts as the people the question names, whether a coarse code may stand for the "
            "exposure."
        ),
        decides="Put a question the agent wrote to the researcher, with its options.",
        why="Without it the agent can only decide alone or give the design up.",
        if_approved="The researcher answers; the agent acts on the answer with its tools, and the "
        "lock question shows the question and the answer.",
        risk="A question can lean on the agent's suggestion; it comes first and is marked, the "
        "numbers it shows come from a release.",
        otherwise="The agent decides with its tools and says in the lock explanation what the "
        "researcher should decide.",
        header="Own question",
    ),
    "experiment_design.keep_design": Checkpoint(
        idea=(
            "A part kept as code built it after another was weighed is a choice too; its reason "
            "belongs beside the choices that were made."
        ),
        decides="Record an alternative the agent weighed for one part, and why it kept the part.",
        why="Without it the lock question shows only what changed, never what was weighed.",
        if_approved="The lock question shows what was weighed and why the part stays.",
        risk="A record changes nothing of the plan; a reason about the size of an estimate would "
        "be a forking path, and the tool asks for none.",
        otherwise="The lock question shows the choices the agent made only.",
        header="Kept design",
    ),
    "experiment_design.set_fork": Checkpoint(
        idea=(
            "A result that holds under another reasonable design is sturdier than one that holds "
            "under one design only."
        ),
        decides="Add, change or remove a comparison design of one hypothesis, or the design that "
        "tells a rival explanation from it.",
        why="It shows how much the result rests on one choice of the design, and what the "
        "hypothesis and a rival each predict a design will show.",
        if_approved="The execution stage runs it beside the design of the plan; the test of the "
        "claim does not change. A design that tells a rival from the hypothesis is locked with "
        "the plan and read beside that rival.",
        risk="Many designs invite picking the one that agrees; each is in the plan before any "
        "result, and none replaces the plan's.",
        otherwise="The plan carries the comparison designs code adds.",
        header="Extra design",
    ),
    "experiment_design.set_forks": Checkpoint(
        idea=(
            "A result that holds under another reasonable design is sturdier than one that holds "
            "under one design only."
        ),
        decides="Add, change or remove several comparison designs in one step, each with its "
        "own result.",
        why="It shows how much the result rests on one choice of the design, for every "
        "hypothesis at once.",
        if_approved="Each design is kept as set_fork keeps one; a design that is refused leaves "
        "the others. The execution stage runs them beside the designs of the plan.",
        risk="Many designs invite picking the one that agrees; each is in the plan before any "
        "result, and none replaces the plan's.",
        otherwise="The plan carries the comparison designs code adds.",
        header="Extra designs",
    ),
    "experiment_design.try_adjustment": Checkpoint(
        idea=(
            "An estimate that moves when a column is adjusted for shows that the column is tied "
            "to both sides of the comparison."
        ),
        decides="Try the design of one hypothesis with another set of adjustment columns.",
        why="Seeing the answer with and without a column shows what that adjustment does.",
        if_approved="Code computes the estimate on the exploration rows and lists it in the "
        "plan beside the design.",
        risk="A design picked because its answer looks best is a forking path; every design "
        "tried is listed so that the choice can be seen.",
        otherwise="Nothing is computed and the plan stays as it is.",
        header="Try design",
    ),
    "experiment_design.measure_power": Checkpoint(
        idea=(
            "Power is the chance that a design detects an effect of the size that matters, if "
            "that effect is real; it belongs to one design and one size."
        ),
        decides="Measure what each design with a stated smallest effect can detect.",
        why="The label of a result rests on its power, and a design that changed since it was "
        "measured has no power yet.",
        if_approved="Code runs each design on simulated tables, with no effect and with the "
        "effect, and writes the power and the label it allows.",
        risk="It takes minutes for each design. A design changed afterwards has to be measured "
        "again.",
        otherwise="The power stays not measured, the result is labelled exploratory, and the "
        "plan states the gap.",
        header="Power",
    ),
    "experiment_design.change_family": Checkpoint(
        idea=(
            "A family is the statistical method that turns the two columns into one effect. "
            "Different families answer the same question in different units."
        ),
        decides="Change the family of one hypothesis to another family of its menu.",
        why="The family fixes what the effect means and whether a second, independent "
        "computation checks it.",
        if_approved="Code builds the design and the first answer of that hypothesis again with "
        "the new family.",
        risk="A family whose second computation is missing gives a number computed once, which "
        "cannot support a claim.",
        otherwise="The family stays as it is and nothing else changes.",
        header="Family",
    ),
    "experiment_design.lock_plan": Checkpoint(
        decides="Lock the test of the chosen finding on the confirmation rows.",
        why="Once locked, the plan is fixed before any confirmation result is seen.",
        if_approved="The plan and its programs are pinned; a later change is a recorded departure.",
        risk="A flaw in the plan stays in every result.",
        otherwise="Nothing is locked. Answer no and type what to change.",
        yours=True,
    ),
}


#: The first round asks one short question: the direction to try on the exploration rows. It
#: locks no test, so it has no idea and no long frame.
def _with_vi(key: str, base: Checkpoint) -> Checkpoint:
    """``base`` with its Vietnamese frame, when ``checkpoint_words_vi`` has one."""
    frame = vi_frame(key, base)
    return worded(base, vi=frame) if frame is not None else base


_DIRECTION = Checkpoint(
    decides="Lock the plan and approve the direction to try on the exploration rows.",
    why="The agent tries these approaches on the exploration rows only; nothing is confirmed.",
    if_approved="The plan is locked. The agent runs the tries and shows what it found. You "
    "choose later which findings, if any, to confirm on the sealed rows.",
    risk="A direction you did not want costs a round of tries, not a result.",
    otherwise="Nothing starts. Answer no and type what to change.",
    header="Lock",
)
DIRECTION = _with_vi("direction", _DIRECTION)


class _ByRound(dict[str, Checkpoint]):
    """The checkpoints, with the one of ``lock_plan`` read by the round of the run: the first
    round shows the short direction question, the confirmation round the lock of the test."""

    _KEY = "experiment_design.lock_plan"

    def _pick(self, key: str, found: Any) -> Any:
        if key != self._KEY:
            return found
        try:
            return DIRECTION if exploring(current_workspace()) else found
        except RuntimeError:  # read outside a run: the confirmation words
            return found

    def __getitem__(self, key: str) -> Checkpoint:
        return self._pick(key, super().__getitem__(key))

    def get(self, key: str, default: Any = None) -> Any:  # type: ignore[override]
        found = super().get(key, default)
        return found if found is default else self._pick(key, found)


CHECKPOINTS = _ByRound({key: _with_vi(key, found) for key, found in CHECKPOINTS.items()})
