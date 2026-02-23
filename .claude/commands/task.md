Task management workflow for the mndv project.

Use this when starting any non-trivial task (3+ steps or architectural decisions).

## Steps

1. **PLAN** — Write a plan to `tasks/todo.md` before touching any code.
   Format:
   ```
   ## Task: <short description>
   Date: YYYY-MM-DD

   ### Steps
   - [ ] Step 1
   - [ ] Step 2
   - [ ] Verify: <how you will prove it works>

   ### Notes
   <design decisions, trade-offs, risks>
   ```
   Create `tasks/` directory if it doesn't exist yet.

2. **CHECK IN** — For anything architectural or multi-file: summarise the plan to
   the user and get a thumbs-up before implementing.

3. **TRACK** — Mark items as you go:
   - `- [ ]` pending → `- [x]` done
   - If a step is blocked, add a `- [!]` blocker note and re-plan

4. **EXPLAIN** — At each major step, one-line summary of what changed and why.

5. **VERIFY** — Never mark complete without proof:
   - Syntax: `C:/Users/Mykhailo/miniforge3/envs/mursvis_3.12/python.exe -m py_compile <file>`
   - Import: `... -c "import <module>; print('OK')"`
   - Run: only if explicitly safe and auto-approved

6. **DOCUMENT** — Append a review block at the bottom of `tasks/todo.md`:
   ```
   ### Review
   - Changed: <files and what>
   - Verified by: <how>
   - Open issues: <none / list>
   ```

7. **CAPTURE LESSONS** — After any correction during the task, run `/lessons`.

## Rules

- If something goes sideways: STOP, re-plan, don't keep pushing
- A task is only done when the verification step passes, not when the code is written
- "Would a staff engineer approve this?" — if uncertain, the answer is no
