## The file as the person holds it

Nobody has checked or cleaned this file. The sealed rows come from the same file, in the same
state. Before you write `claims.json`, also hand back `cleaning.json`: a list with one entry for
each thing wrong with the file, `[]` when there is none:

`{"column": "<name>", "what": "<what is wrong>", "rows": <how many rows of data/<file> hold it>,
"done": "<what you did about it>"}`

Decide in `plan.json` how each is handled, so the sealed rows are treated the same way.
