---
name: question-purpose
when: At the start of the stage, before any question is proposed; when the researcher cannot say why a question matters; when the data came with a domain the agent was not sure of.
stages: question
phases: [context]
---

# What the answer is for

A question is worth the study when its answer helps someone understand a problem or decide what
to do. Read the selected documents as context and clarify what the researcher wants to learn.

## Ask in plain words

- Who will use the answer, and what will they decide with it?
- If the answer is A, what do they do? If it is B? When both lead to the same action, the
  question carries no information: say so, kindly, and look for one that does.
- What do you already know, or believe, about it?

Offer two or three example goals the researcher can pick or edit; never ask an empty "what is
your research goal". Once the researcher answers at the `goal` stop, record it with
`question_write_purpose` (use, users, what A leads to, what B leads to) in their words, and do not
ask the goal again: go on to the domain and the `sensitive` stop. "I do not know" is always an answer: then only describe questions go on,
and the study records "goal not stated".

## The domain

For a literature-only Run, use the selected documents and the approved scope for public sources.
Propose questions without dataset columns. State what the literature establishes and what would
need empirical data. A research brief can be completed with the chosen question and synthesis,
with the hypothesis deferred if its justification is too weak. Missing data is expected here.

When there is a pinned data handoff, read its dictionary, timing and limits. Ask one plain
question at the `domain` stop if the research setting is unclear. If a data-dependent question
cannot be answered with the available data, propose a feasible scope or record a data need.
Use `question_stop` only when the researcher agrees there is no useful research direction.

## Ethics

Ask once whether the study touches sensitive data or a vulnerable group (`ask_researcher`, stop
`sensitive`, "yes" or "no"). "I don't know" counts as yes. When it is yes, or a column or the
question touches a sensitive attribute (health, ethnicity, religion, income, a minor, a vulnerable
group, named in the data or the topic itself), show the five questions of `research-ethics` and
record the answers at the `ethics` stop. When the researcher
said no and nothing named touches such an attribute, do not ask the five questions or the
`ethics_review`: each stop costs the researcher time. Do not block; remind.

## How each stop is recorded

Every stop (`goal`, `domain`, `sensitive`, `ethics`, `gap`, `theory`, `rivals`) is an
`ask_researcher` call with options, one recommended (what you would decide from the goal and the
evidence; at `sensitive` and `ethics`, the answer that protects people); the answer becomes a
decision on the record, and an answer the researcher leaves to the system is kept as not known.
Ask one stop at a time, only when the phase needs it.
