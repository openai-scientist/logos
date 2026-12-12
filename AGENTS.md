Start from `README.md`. Commands: `task --list`; each `task test:*` says when to run it.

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
