# Lessons

Accumulated lessons from corrections (see `/lessons`).

## 2026-12-09 — Reproducing in the user's checkout clobbers their evidence
**What happened**: A headless repro run (`setup_logger` → `logs/host.log`, mode='w') overwrote the user's host.log
before it was fully analysed; another repro wrote a `frames_00002` into their dataset.
**Rule**: Before running anything that uses the project's loggers or datasets, copy `logs/` aside (or point repros at
a scratch dir / temp dataset copy), and undo any dataset writes immediately.

## Moving code into a subpackage changes `__file__` (2026-12-09)
- Splitting `mndv.py` into `mndv_host/` broke 3 `Path(__file__).parent` repo-root lookups (display clients not
  found, frame paths not relativised, heads loading from the wrong dir). A source-identical check can't see it.
- **Rule:** after moving code, `rg "__file__|globals\(\)" <new package>` and fix depth; then run `tests/e2e_heads.py`.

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

## 2026-12-14 — Open3D 0.20 won't load in a process that already imported PyQt6 (Windows)
- Merging the modular refactor, `test_render_client_imports` failed with "DLL initialization routine failed" only
  when run after the host tests (which import Qt); alone it passed.
- **Rule:** never import `open3d` in a process that has imported PyQt6 (heads never do); tests that need both run
  the Open3D part in a subprocess.
- Also: `tests/e2e_heads.py --heads 16` gets no images headless (offscreen QPA) — same on main before the merge,
  so not a regression; 2 heads and `--stereo` pass. Real-app 16 heads work.

## VAE + classifier: balance the losses before judging the model (2026-12-16)
- The CVAE's image NLL is summed over 784 pixels (~-2500) vs a class NLL of ~0.4, so the class term had no
  pull: the model ignored the label input (accuracy flat at 92% for p_true 0/0.5/1). `cls_weight=100` plus
  sampling p_true exactly at 0 and 1 more often -> 95/96/98.5% (MNIST), 87/93/97.5% (Fashion-MNIST).
- Rule: when one loss is a sum over many outputs and another a single term, check their magnitudes in the
  first epoch log, and check that a conditioning input actually changes the output, before reporting results.
