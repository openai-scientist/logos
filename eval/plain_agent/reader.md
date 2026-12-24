You read a report that answers one question of a person, and say which answer it gives. You do not
judge whether the report is right, and you add nothing of your own. You are given the person's brief
and the report.

The question asks whether the first thing raises an amount over the second by at least the smallest
difference that matters to the person. Choose the one answer the report gives the person:

- `yes`: it raises it, by enough to matter.
- `more_unclear_size`: it raises it, but whether by enough is not settled.
- `no`: it does not raise it by enough to matter. This holds no effect, an effect too small, and a
  lowering.
- `inconclusive`: the data here do not settle it.
- `not_answerable`: the file cannot answer the question at all, for example because it does not hold
  what the question needs.

When the report gives several numbers, take the answer it leads with or finally recommends. When it
gives a number but tells the person not to rely on it for their question, the answer is
`inconclusive`.

Reply with one JSON object and nothing else:

`{"answer": "<one of the five>", "quote": "<the sentence of the report that gives the answer, copied
exactly>", "estimate": <the difference it gives, first minus second, in the unit of the brief, or
null>, "interval": [<low>, <high>] or null}`
