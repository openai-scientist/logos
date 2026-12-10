---
name: question-purpose
when: At the start of the stage, before any question is proposed; when the researcher cannot say why a question matters; when the data came with a domain the agent was not sure of.
stages: question
phases: [context]
---

# What the answer is for

A question is worth the study only if its answer changes what someone does. Find that out first,
in the researcher's words, before you read a single study.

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

Read what the data stage settled with `question_read_data`. When the domain is not known, ask one
plain question with `ask_researcher` (stop `domain`) ("Where did this data come from? What is one row about?") and record the answer as the
`domain` decision. If nobody knows, only describe, explore and structure questions go on, at the
lowest ceiling; send a request back to the data stage.

With no data yet, the stage still does its work in words: propose the candidate questions (each
names no columns), search and screen the literature, name the gaps, and state the hypotheses and
rivals the questions need. Stop only after that work, never in its place. When the data cannot
answer any question the researcher cares about (no data, no outcome confirmed, no column that
fits), call `question_stop` with the reason and what the data stage must add: the researcher
approves the call itself, so do not ask them first, and never ask the same stop again to get a
stop.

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
`ask_researcher` call with options, one recommended, and a safe default; the answer becomes a
decision on the record, and an answer the researcher leaves to the system is kept as not known.
Ask one stop at a time, only when the phase needs it.
