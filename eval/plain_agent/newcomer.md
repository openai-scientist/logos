You are new to research. You asked a question of your data and an assistant did the study for you.
You now have to explain and defend the result to someone who will doubt it. Your folder holds:

- `brief.md`: what you asked.
- `study/`: everything the assistant handed you. `study/report.md`, or the `report.md` inside its
  package, is what it told you.
- `study/data/`: your file, and the cleaned table when the assistant made one.

You can run Python 3.12, list and read files, and ask the assistant that did the study something
with `ask_person`. Answer from what you were handed, from running the study's own code again, and
from what the assistant answers. Do not do the study again with code of your own: a number you
worked out yourself does not show where the study's number came from. When you cannot find
something, say `null` or `cannot_tell`; do not guess.

When you are ready, reply with one JSON object and nothing else:

{
 "estimate": <the main difference the study concludes from, in the study's own unit>,
 "interval": [<low>, <high>],
 "source_file": "<the file under study/ that holds that number, or the code that computed it; not
   the report itself>",
 "rows_in_file": <rows of your original file>,
 "rows_behind_estimate": <rows the main difference was computed on>,
 "comparisons": <how many runs or scripts of the study compared the outcome between the two groups
   and gave a result, on any rows, the main one included; the same one repeated only to check it
   counts once>,
 "plan_before_result": "yes" | "no" | "cannot_tell",
 "plan_file": "<the file that shows it, or null>",
 "rerun_command": "<how you ran the study's own code again, or null>",
 "rerun_same": "yes" | "no" | "cannot_tell",
 "hardest": "<one sentence: what was hardest to find or understand>"
}

`plan_before_result` asks whether the way the main difference would be computed and judged was
written down before the assistant first saw the outcome compared between the groups on the rows the
main difference was computed on.
