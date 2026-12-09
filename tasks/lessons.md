# Lessons

Accumulated lessons from corrections (see `/lessons`).

## 2026-12-09 — Reproducing in the user's checkout clobbers their evidence
**What happened**: A headless repro run (`setup_logger` → `logs/host.log`, mode='w') overwrote the user's host.log
before it was fully analysed; another repro wrote a `frames_00002` into their dataset.
**Rule**: Before running anything that uses the project's loggers or datasets, copy `logs/` aside (or point repros at
a scratch dir / temp dataset copy), and undo any dataset writes immediately.
