Start from `README.md`. Commands: `task --list`; each `task test:*` says when to run it.

## Guide the agent, do not block it

Only the seven integrity rules may block (plans/direction/logos-final.html, D2): provenance;
no peeking (fit inside folds, sealed rows opened once, leaking or forbidden columns); full
denominator; claim not above evidence (a level is a label, it never hides a result); independent
check; the person decides changes of meaning; reproducibility. A block says in one sentence how to
clear it.
Everything else guides the agent (its instructions, a note in a tool result) or becomes a
limitation in the report. Never fix a failed run by adding a refusal, a 409, a blocking Problem,
a required phase exit or a minimum count. Before writing one, name the integrity rule it protects;
if none, write guidance or a limitation instead.

## A fix replaces, it does not pile up

A fault is not a reason to add a thing for that fault. Ask in this order: can its cause be taken
away; can what already handles this case be changed to cover it; only then, what is the least to add.
Before adding, answer: "what does this make unnecessary?" The same change removes that, its texts and
its tests. When nothing goes, the commit body says why in one line starting `Grows:`. Two ways to do
one thing are a fault, also when both work.

## Never wait for tests

Go from small to large, and go on working while each step runs in the background:
- each edit: the one test of the behaviour you changed, then `task test:light`;
- a finished change: `task test:impact`;
- a version to release or freeze: `task test:critical`, once, after every review and mend is in.
Never run everything to see whether a small change works, and never run it again for a change to
tests alone: run those tests. A test over about 10 seconds is made faster or marked `slow`.
A test outside the product (`eval`, `scripts`) runs when its own code changes and holds nothing up.

## Commit messages

Use Conventional Commits for every commit: `<type>(<scope>): <short description>`.
Choose a meaningful scope and the type that matches the change, such as `feat`, `fix`,
`refactor`, `docs`, `test`, `perf`, `build`, or `chore`. For example:
`fix(explore): restore confirmed evidence on session reads`.
01. Check finished work against the completion criteria. Don’t double-check work you already verified.
02. Review the finished work once. Don’t review every tool call.
03. Don’t write out your reasoning.
04. Work from the goal, the reasons behind it, and the completion criteria. Don’t follow a fixed sequence of steps unless the order matters.
05. Use general tools like shell or SQL. Keep a narrow tool only if it enforces a boundary.
06. Delegate to a sub-agent only when it’s worthwhile. Don’t treat delegation as required.
07. Plan around the real token limit. Don’t stop early while the work is unfinished.
08. Use elapsed time against the limit to pace the work.
09. Don’t add extra checks for IMPORTANT, MUST, or “be extra careful”.
