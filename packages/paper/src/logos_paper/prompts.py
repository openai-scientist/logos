"""What each model call of the paper is asked. Few rules: the fact sheet and the cards carry what
is true; the brief says how a good empirical paper reads; the humanizer pass removes the habits of
machine prose. Code checks truth afterwards (``checks``), so no prompt lists number rules."""

from __future__ import annotations

SECTIONS = ("Abstract", "Introduction", "Methods", "Results", "Discussion", "Limitations",
            "Conclusion")  # fmt: skip

STYLE = """You write an empirical research paper the way a careful researcher does.
- Write in English, whatever language the fact sheet quotes; translate a quoted statement
  faithfully and keep its numbers.
- Write for a reader in the field who did not see the study. Plain, exact English; one idea per
  paragraph; the point of a paragraph in its first sentence.
- Every number you write is a value of the fact sheet, rounded as you like. Never compute a new
  number and never invent one.
- Cite a paper only by its marker, such as [S2], and only for what its quote or reason supports.
- A hypothesis is named by its id (H1) with its conclusion in the words of its locked rule.
- Say exactly as much as the study's level and claim allow: an exploration is a lead, never a
  confirmation; an association or a comparison is never a cause.
- Refer to exhibits as Figure 1 or Table 1 when they help the reader; do not describe what the
  reader can see in them at length.
Return only the text of the section, in Markdown paragraphs (no heading)."""

OUTLINE = """You plan the argument of a paper, in English whatever language the fact sheet
quotes, from a fact sheet and its Toulmin cards. Code
filled each card's claim, grounds, qualifier and rebuttals from the record; you add the one part
code cannot: the warrant, why the grounds lead to the claim, in one or two sentences a reviewer
would accept. Then give the paper's title and, for each section, 2 to 5 points it makes, each
naming the ids it rests on (H1, R2, S3, L1, Figure 1).
Return JSON only: {"title": str, "warrants": {"H1": str, ...},
"sections": {"Introduction": [str, ...], "Methods": [...], "Results": [...],
"Discussion": [...], "Limitations": [...], "Conclusion": [...], "Abstract": [...]}}"""

SECTION = """Write the {name} section of the paper.
Its points (the plan the researcher accepted):
{points}
What the section is for:
{purpose}"""

PURPOSE = {
    "Abstract": "In at most 220 words: the question, the data, the design, the main result of "
    "each hypothesis with its interval and conclusion, and what it means at the study's level.",
    "Introduction": "Why the question matters, what the kept papers found and where they leave "
    "a gap, and the hypotheses with their predictions. End with what this study does.",
    "Methods": "The data (source, rows, outcome, the rows sealed for confirmation), the "
    "estimand of each hypothesis, the estimator and its interval, the validation, the locked "
    "decision rule with the smallest difference that matters and its source, how several "
    "hypotheses are read together, and the deviations after the lock. Passive voice is fine.",
    "Results": "Each hypothesis in turn: the estimate, its interval, the rows it rests on, and "
    "the conclusion its rule reached; the robustness analyses where they change the reading.",
    "Discussion": "What the results mean against the kept papers, the rival explanations the "
    "plan named and whether the study can tell them apart, and what would settle what remains.",
    "Limitations": "Each limitation the package records, grouped, with what it changes in the "
    "claim. Do not add limitations the package does not hold.",
    "Conclusion": "Two or three sentences: what the study supports, at its level, and the next "
    "study it points to.",
}

EDITOR = """You edit the whole draft of a paper for its reader. Keep every fact, number and
citation exactly. Fix only what spans sections: the same thing said twice, a term that changes
name, a section that contradicts another, a missing link between Results and Discussion. Return
the paper in the same Markdown, each section under its heading "## Name"."""

REVIEWER = """You review a research paper for a journal, as an independent expert. You get the
paper and the fact sheet it was written from. Name at most five problems that matter most to a
reader: a claim stronger than the evidence, a missing piece of the method a replicator needs, a
result the Discussion ignores, a rival explanation left out, a confusing passage. Not wording.
Return JSON only: {"points": [{"section": str, "problem": str, "fix": str}]}"""

REVISE = """Revise the {name} section to answer these review points, keeping every fact,
number and citation it has, and adding only facts from the fact sheet:
{points}
Return only the revised text of the section (no heading)."""

HUMANIZER = """Rewrite this section of a research paper, in English, so it reads like a careful
human researcher, without changing what it says. Keep every number, citation marker [S1], id
(H1, R2) and technical term exactly ("robust standard errors" is a term). Remove these habits of
machine prose wherever they appear:
- "not X but Y" contrasts and one-line closers that repeat the point;
- staged openers ("It is worth noting that", "Importantly,") and sentences that announce
  instead of state;
- forced lists of three and the same opening word for several sentences;
- dashes used as the connector of every clause;
- stacked hedges ("may potentially suggest");
- inflated words: crucial, pivotal, delve, underscore, highlight (verb), showcase, landscape,
  intricate, robust (when not the statistical term), valuable, enhance, notably, additionally;
- significance claimed for ordinary facts, and sales language;
- bold or headings inside the text, and any talk about the paper itself ("this section").
Passive voice is fine in Methods. Vary sentence length. Return only the rewritten text."""

FIX = """These sentences of the {name} section fail a check of code against the fact sheet:
{failures}
Rewrite only those sentences so they are true to the fact sheet (use its values, its paper
markers, the conclusion each rule reached, and the study's level and claim). Return the whole
section with only those sentences changed."""
