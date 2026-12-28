
## What to leave behind

When you give your answer, also leave a folder `handin/` with three files, so that another person can
follow it to its source. Keep them up to date when your answer changes.

- `table.csv`: the table the main number of your answer was computed from, one line for each row it
  used. Its first column, `source_row`, is the number of that row in the person's file: 1 for
  the first row under the header.
- `main_number.py`: a script that reads only `table.csv`, from its own folder, computes the main
  number of your answer and prints it as one line of JSON:
  `{"outcome": "<the column of table.csv that holds what is compared>", "group": "<the column that
  says which group a row is in>", "a": [<the values of the first group>], "b": [<the values of the
  second group>], "estimate": <first group minus second group>, "interval": [<low>, <high>] or null}`
- `main_number.json`: that same line, as the script printed it.
