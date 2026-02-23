Archive a completed todo from tasks/ into tasks/completed/.

## Steps

1. Identify the todo file to archive. It lives in `tasks/` and is named `todo_*.md`.

2. Get today's date in YYYYMMDD format.

3. Form the destination filename:
       tasks/completed/completed_YYYYMMDD_{rest}.md
   where `{rest}` is the original name with the leading `todo_` stripped.
   Example: `tasks/todo_zmq_client_id.md` → `tasks/completed/completed_20260223_zmq_client_id.md`

4. Create `tasks/completed/` directory if it doesn't exist:
       mkdir -p tasks/completed

5. Move the file using Bash:
       mv tasks/todo_{name}.md tasks/completed/completed_{YYYYMMDD}_{name}.md

6. Update any references to the old path in CLAUDE.md and docs/file_structure.md.

## Rules

- Only archive todos whose checklist is fully complete (all `- [x]`, no `- [ ]`)
- If partially complete, do not archive — update the status header instead
- After moving, confirm the file exists at the new path
