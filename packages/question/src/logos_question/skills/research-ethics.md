---
name: research-ethics
when: When a question touches a sensitive attribute or a vulnerable group; when the researcher chooses the question; when a finding could harm the people in the data.
stages: question
phases: [context, critique]
---

# Five questions before the study goes on

Show them as a checklist. Ask each at the `ethics` stop with `ask_researcher`,
the item's key as the subject; an item left without an answer goes on as a limitation.

1. `purpose`: is the data allowed to be used for this purpose? Compare the question with why
   the data was collected and what people consented to. If new data will be collected from
   people, the university's review board decides, not this stage.
2. `identify`: can a person be identified? Code warns when a level of a column holds few rows.
3. `harm`: could the question harm or stigmatise a group? Ask for the purpose; suggest asking
   about conditions that can change (financial support, distance to school).
4. `overreach`: does the conclusion go beyond the evidence? When an exposure is an attribute a
   person cannot change (ethnicity, sex, origin), ask the researcher to mark it at the
   `attribute` stop (the column as the subject): code then refuses any causal claim on it.
5. `transparency`: is it clear what the AI proposed and what the researcher did?

The system reminds and records; it does not judge for the researcher, the supervisor or the
board. The only hard block is code's: private data never leaves the environment allowed for it.
When the data are sensitive, the researcher looks at the answers again before the handoff
(`ethics_review` stop); otherwise nobody is asked.
