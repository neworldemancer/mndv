Self-improvement loop for the mndv project.

Use this in two situations:
- **At session start** — review existing lessons before diving in
- **After a correction** — capture the pattern immediately while it's fresh

---

## At session start

1. Check if `tasks/lessons.md` exists. If not, nothing to review — skip.
2. Read it and note any rules relevant to the current session's work.
3. Brief mental summary: "what have I been corrected on in this project?"

---

## After a correction from the user

1. Identify the pattern:
   - What did I do wrong?
   - Why did I do it (root cause, not just symptoms)?
   - What is the correct rule going forward?

2. Append to `tasks/lessons.md` (create the file and `tasks/` dir if needed):

   ```
   ## YYYY-MM-DD — <short title>
   **Mistake**: <what I did>
   **Root cause**: <why I did it>
   **Rule**: <actionable rule to prevent recurrence>
   ```

3. Keep rules **specific and actionable** — vague entries like "be more careful" are useless.
   Good: "Before any Bash call, verify the command prefix matches an allow rule in settings.local.json"
   Bad: "Don't run commands that need approval"

4. Ruthlessly prune: if two lessons say the same thing, merge them.

---

## Example entry

```
## 2026-02-23 — Ran Bash without auto-approval
**Mistake**: Ran syntax check via Bash after user said "no intervention needed"
**Root cause**: Treated verification as inherently safe without checking the permission model
**Rule**: Only use `C:/Users/Mykhailo/miniforge3/envs/mursvis_3.12/python.exe -m py_compile <file>`
for syntax checks — this form is in the allow list. Any other Bash invocation may prompt.
```
