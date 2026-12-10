"""The question core: questions with an open kind, optional hypotheses, the ceiling and the
integrity rules, over the study record of the data core."""

from pathlib import Path

#: The Skills of the question agents: Markdown files with a frontmatter of ``name`` and ``when``.
SKILLS = Path(__file__).parent / "skills"
