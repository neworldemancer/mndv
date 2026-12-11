# Lessons

Accumulated lessons from corrections (see `/lessons`).

## 2026-12-09 — Reproducing in the user's checkout clobbers their evidence
**What happened**: A headless repro run (`setup_logger` → `logs/host.log`, mode='w') overwrote the user's host.log
before it was fully analysed; another repro wrote a `frames_00002` into their dataset.
**Rule**: Before running anything that uses the project's loggers or datasets, copy `logs/` aside (or point repros at
a scratch dir / temp dataset copy), and undo any dataset writes immediately.

## Repeat: e2e run in the main checkout overwrote the author's client logs (2026-12-10)
- Ran the host->heads e2e test in `C:\Users\Mykhailo\dev\mndv` "just to check native heads" — clobbered
  `logs/client_*` + display logs again. Same root cause as the first lesson: convenience over the rule.
- **Rule (hard):** anything that spawns heads or writes `logs/` / `datasets/` runs in a worktree
  (`git stash create` + `git worktree add --detach` gives one with uncommitted changes, no commit needed).

## 2026-12-11 — e2e "PASS" without resizes missed a head-killing bug
- The 16-head e2e passed, but in the real app 12/16 heads died: every viewport RESIZE created a new renderer and the
  stashed old ones exhausted Filament's 32 Vulkan timer queries (~8 renderers per process).
- The test only exercised load + render; the real UI sends a burst of RESIZEs while laying out the grid.
- **Rule:** e2e for heads must replay the real host command mix (several RESIZEs, frame switches, field toggle),
  and check each head's `.out` (native aborts land there, not in `client_N.log`).
