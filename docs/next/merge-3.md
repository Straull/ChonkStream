# Recorded runs, context and internals together

What is only true once `runs.md`, `context.md` and `internals.md` are combined. For the agent who folds the documents.

- **Forget this** also deletes the recorded runs of the chat, the state that was put aside for a job, and the recordings of the
  internals API whose request named the chat (`"conversation":"ID"`). Jobs forked from its runs are listed, not ticked; ticking one
  deletes the job, its run and its log lines.
- **Retention** has three more kinds: `recorder` (recorded runs), `job` (jobs that have ended), `internals` (recordings).
- **Incognito** requests are never recorded as a run, also when a program sends tools. Their state is not put aside when a job takes
  the engine: the conversation is read again afterwards. `"internals"` with `"output":"file"` is refused (400); streaming works.
- **The question of a job** has `summary_hidden` and `arguments`, as the approval card of a chat: a cut summary says so and the full
  arguments are open.
- **Two chats never share a recorded run**, even when they begin with the same messages.
- **uninstall.ps1** keeps the data folder (`data\` and `dist\data\`: chats, runs, snapshots, tool settings) unless `Sessions` is named.
  `tools\storage.ps1` shows its size.
- Options to add to the usage page: `--record on|off`, `--record-gb N`, `--internals-gb N`. New decision in the audit log: `job_grant`.
