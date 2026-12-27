# Terminology

- The **Supervisor** reviews observations and proposes which task should be active and which task owns each reviewed turn.
- A **Task Profile** associates a task’s name and version with its prompt and confirmed history.
- The **Context Bank** stores a session’s task profiles, active task stack and checkpoints.
- The **Observation Buffer** temporarily holds recent images for review while task ownership is uncertain.
- **Retrospective Boundary Detection** looks back through reviewed observations to find the first evidence of the incoming task.
- **Context Switching** makes another task’s prompt and history active.
- **Context Backfill** is the optional component that holds verified observations for the incoming task.
- **Context Backfilling** temporarily supplies a task with verified observations captured before task ownership was confirmed.
- **Context Restoration** reuses a returning task’s previously confirmed history when it remains compatible with the current task stack.
- **History Isolation** keeps each confirmed observation–response pair in the history of the task that owns it.
- **SASH** (Sliding-And-Sawtooth Hybrid) combines a sliding window of recent observation–action pairs with longer-lived reasoning episodes.
