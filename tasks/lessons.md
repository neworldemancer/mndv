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

