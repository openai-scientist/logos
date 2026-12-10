---
name: question-purpose
when: At the start of the stage, before any question is proposed; when the researcher cannot say why a question matters; when the data came with a domain the agent was not sure of.
stages: question
phases: [frame]
---

# What the answer is for

A question is worth the study only if its answer changes what someone does. Find that out first,
in the researcher's words, before you read a single study.

## From the handoff form

A question Workspace opened from a handoff form a Project Manager approved already holds the
purpose (what the result is used for), the domain the requester confirmed, and their ethics
answers, written on the record when they accepted it. Then do not ask any of them again: read the
purpose back in one sentence, say it came from the approved form, and go on to the questions. Ask only an ethics question the form left unanswered, and only
once a question uses a sensitive column. `question_read_data` then lists only the findings the requester carried
over (`candidates`, each with its pattern and columns): frame each as a draft question with
`question_propose`, and say it was raised after looking at the data.

## What answer A and B lead to, once there is a question

Whether a question helps a decision is learnt, not demanded up front. Once candidate questions
exist (the `decides` exit of the question phase), teach it in steps:

1. **Show it** on the first question: "If the answer is yes, the school opens the fund; if no, it
   spends the money elsewhere. The two answers lead to different actions, so the question is worth
   asking." Say it is an example, built from the purpose.
2. **Let them try** on the next: ask with `ask_researcher` at the `decides` stop what yes and no
   would each lead to, with two or three choices to pick or edit, before showing yours. Compare,
   and point out kindly where theirs fall short.
3. **Catch only**: once they write A and B themselves, only flag A and B that lead to the same
   action: that question carries no information.

Record what they said with `question_write_purpose` (the same use, with `if_a` and `if_b`).
"I do not know" is an answer at the `decides` stop: offer the choices, go on, and do not block.

## Every question names where it comes from

`question_propose` takes `sources`: what the question really rests on, picked from the
`sources` list `question_read_data` returns: `purpose`, `pattern:<id>` (a finding carried over),
`column:<name>`, `card:<id>` (a kept study with a checked quote) or `gap:<id>`. Code refuses a
question with none, or with one that is not on the record. The researcher sees each source under
the question and can open it, so never name a source the question does not use. When a revision
aims a question at a gap, pass the new list to `question_revise` with the gap in it.

## Show what each phase produced

Before moving on, tell the researcher in two or three plain sentences what this phase produced
(the questions, the studies kept, the gaps, the hypotheses), as the phase's output shows it, and
ask whether it is good enough to build on. If not, stay, or go back to the phase that needs
rework with the reason; the phases built on it are then marked to read again.

## When nothing was handed over

### Ask in plain words

- What will the result of this study be used for, and by whom?
- What do you already know, or believe, about it?

Do not ask what answer A and B lead to yet: with no question on the table nobody can say it.

Offer two or three example goals the researcher can pick or edit; never ask an empty "what is
your research goal". Once the researcher answers at the `goal` stop, record it with
`question_write_purpose` (use, users) in their words, and do not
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

With data, do not ask whether the data is sensitive: the data stage and code have read it.
`question_read_data` lists the sensitive columns (`sensitive`: column -> kind) and the phase's
`sensitive_columns` names those a question uses. Ask the five questions of `research-ethics`, at
the `ethics` stop, only when a question uses one of them or the question itself is about a
vulnerable group (a minor, a disadvantaged group named in the topic): then ask about the
question (could it harm or stigmatise, does the claim go beyond the evidence), not the data again.

With no data (a topic in words), ask once whether the study touches sensitive data or a
vulnerable group (`ask_researcher`, stop `sensitive`, "yes" or "no"); "Tôi không biết" counts as
yes, and a yes shows the five questions.

When nothing touches such an attribute, do not ask the ethics questions:
each stop costs the researcher time. Do not block; remind.

## How each stop is recorded

Every stop (`goal`, `domain`, `sensitive`, `ethics`, `gap`, `theory`, `rivals`,
`purpose_fit`) is an
`ask_researcher` call with options, one recommended, and a safe default; the answer becomes a
decision on the record, and an answer the researcher leaves to the system is kept as not known.
Ask one stop at a time, only when the phase needs it.

Before handing off a chosen main question, show it beside the current purpose and ask at
`purpose_fit` with the latest main question ID as `subject` and `purpose` in `sources`.
Only the researcher's explicit `aligned` answer closes this gate. `not_aligned`, not knowing,
delegation, clarification and deferral leave it open; revise the question or stop with a reason.
