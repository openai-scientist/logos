# Privacy statement

## What this covers

This is what the Platform does with the data you add: your dataset files, your research case and the work of the research runs. It describes what the code does. It does not promise that sensitive data never leaves the machine that hosts the Platform: read the next sections before you add data that you may not share.

## What leaves the host

A model never sees a row of your table. The following do leave the host, in requests to the services named in the next section:

- Column names and the types the Platform finds for them.
- Level labels of a categorical column, only when at least 5 rows hold the level (the minimum cell count, 5 by default).
- Aggregates computed by code: counts, means, estimates and similar summaries.
- Your research case: the problem, the intent, the context and the references you wrote.
- Literature queries: the search terms a stage sends to a literature service.
- Your email address, to send you sign-in codes and notices.

## Local data card releases

A Local Node releases a signed data card with column positions, types, fixed flags and rounded aggregate counts. Some releases contain only fixed bands. A data card may include a rounded mean and standard deviation when its disclosure floor permits.

The card withholds category values, category labels, user-missing codes, multi-response separators, quantiles and extremes. Names may be positional aliases. The Platform uses the column names or aliases already shared at registration when it displays the released card.

## Where it goes

Each item goes only to the service that needs it:

- The model gateway that the administrator of this Platform chose. It receives the prompts of the stages and of the AI PI. Ask the administrator which provider stands behind it and under which terms.
- Literature services, to look up papers and check references.
- Dataset repositories, when a stage searches for or imports a public dataset.
- Resend, to deliver email.
- Cloudflare R2, to store files, when the administrator set it up. Otherwise files stay on the disk of the host.

## Keys

Model keys that you or the administrator saved are stored encrypted by the Platform. A key travels with a request to an engine and is held in the memory of that engine only. Engines do not write keys to their run files.

## Delete a project

Deleting a project removes its rows and its stored files from the Platform straight away. The engines and the AI PI keep their own working copy of each run: the table the dataset stage read, the inputs of each stage and the record of each consultation. The Platform asks each of them to delete its copy, and asks again until the service answers, so a service that is down delays the deletion but does not cancel it.

The audit log keeps which actions happened in the project, under its id, and loses their details, such as project, dataset and file names. A dataset that a run used cannot be deleted alone; delete the project instead.

## Retention

Ninety days after a research run ends, its engines delete their copy of the run (the administrator can change the number of days). The Platform keeps the run's record and its published artifacts until you delete the project. A later rerun of a stage whose engine copy is gone starts that stage from its first step.

## Delete your account

You can delete your account while you own no project: delete your projects or hand them over first. Deleting the account erases your email address, your name, your picture and your Google link, ends all your sessions and removes you from the projects you joined. What you added to other people's projects stays there, shown as a deleted user. The audit log keeps your user id and no email address.

## What this statement does not cover

Copies that the operator of the host makes, such as backups of the database and of the storage, and copies that a model, literature, repository, email or storage service keeps under its own terms. A flag on a column that may hold personal data is a warning to you: the Platform does not block the column.
