---
name: literature-and-gaps
when: When you search, screen or read studies; when you name a gap; when the literature disagrees.
stages: question
phases: [literature, gaps]
---

# Studies you can quote, and what they leave open

## Search and screen

Scope first, then a rapid or systematic review. Search several sources and follow citations.
Write the screening criteria before you screen and keep every study you set aside with its
reason. A study enters the review only as a card made from a record the search returned: never
cite a study from memory. Quote the passage a claim rests on, word for word; code checks it and
an unchecked card is never cited. A retracted study is set aside. Search with
`question_search_literature`, screen each record with `question_add_source` and name a gap with
`question_add_gap`, on the cards it rests on.

## The researcher's own library

The researcher may already have a literature review: the PDFs uploaded to the project's files.
Start there. List them with `question_read_library`, read each with `question_read_file` (in
parts), and screen it against the protocol with `question_add_library_source`, copying the quote
word for word from what you read: code checks it against the stored PDF. Then follow the
citations of the kept cards that carry a DOI with `question_find_related` (the works they cite
and the works citing them) and screen what comes back with `question_add_source`. Tell the
researcher which studies came from their library and which you found.

When the library has PDFs, write a provisional protocol before screening its first file. Screen
every PDF, including those you set aside. If text cannot be extracted, use
`question_exclude_unreadable_library_file` with an honest reason. Then revise the protocol: each
include/exclude line and query must cite the kept library cards it comes from in
`library_sources_json`, such as `{"students": ["card:<id>"]}`. If none were kept, give an
explicit `library_fallback` reason instead. Ask the researcher at the `library_protocol` stop,
with the current protocol ID as subject, the card refs as sources, and an `approve` option. Only
an explicit choice or answer `approve` opens external search. `question_search_literature` and
`question_find_related` refuse while a PDF is unscreened or this approval is missing. A PDF
uploaded later must also be screened before any further outside search.

## Gaps

A gap is what the literature has not answered. Name its kind and cite the cards it rests on:

- **context**: answered elsewhere, not for this population, place or time;
- **conflict**: studies disagree; say on what;
- **method**: answered only with a weak design;
- **measurement**: the concept was measured badly or differently;
- **new**: nobody asked; cite the studies your search screened and found off target.

Ask the researcher which gap is worth the study and why it matters to them; record it as the
`gap` decision.

## Read the questions again against the gap

The candidate questions were drafted before any study was read: a first draft. Once the gap is
confirmed, read each question beside it and draft the revision that aims at it, by the kind of
gap: a **context** gap narrows the population to the one the gap names; a **conflict** gap asks
the side the studies disagree on; a **method** or **measurement** gap names the column that
measures it better. Write the draft with `question_revise` (a new version of the question, not a
new candidate; `aims_at` says the gap and what changed); code sets its ceiling again. A question
that already aims at the gap needs no draft.

Then ask the researcher at the `refine` stop, the old and the new side by side: take the
revision, edit it, or keep the old question. Never take it for them. Their answer is the `refine`
decision. A question that
changes its meaning later (a new question, or new text, kind, columns, population or unit)
opens this again: check the studies and the gap still fit it, search again if not, and ask again.

## Studies from another context

Use them to frame the question and choose rivals, not to inherit a number: published effects
are often inflated. Vietnamese studies count: search them by name and add a document the
researcher brings, quoted like any other.
