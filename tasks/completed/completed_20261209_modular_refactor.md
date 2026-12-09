## Task: Modular layout for isolated further R&D
Date: 2026-12-09
**Status**: Done (v3.7.16, branch `refactor/modular-layout`)

### Goal
Large single files (`mndv.py` 2470, `display_client.py` 1681, `mndv_cli.py` 1199 lines) made every task touch
the same files. Split them so each open task maps to one or two small modules, add fast verification, and a
workflow to do tasks in isolation.

### Plan
- [x] Host: `MainWindow` → mixins in `mndv_host/` (clients, filters, panel, controls, data_io) + dialogs, viewport, common
- [x] Display: renderers → `mndv_display/` one file per kind; package logger `mndv_display` wired in `setup_logger`
- [x] Render head: `_cmd_*` → `mndv_render/commands.py`, `_query_point_at` → `mndv_render/picking.py`
- [x] Pure-move check: per-method source hashes of 12 classes identical before/after
- [x] Fix moved `__file__` repo-root lookups (3 places — display-client spawn, frame path relativisation, head frame load)
- [x] `tests/test_smoke.py` (pytest dev group) + `tests/e2e_heads.py`
- [x] Docs: CLAUDE.md (Code Map, verify commands, worktree workflow), architecture, file_structure, env_setup, CHANGELOG, readme
- [x] "Touches:" line in every open todo

### Verification
- ruff F-checks clean except pre-existing F541/F841 nits (left untouched)
- pytest: 7 passed on Windows `.venv` (1.5 s) and WSL `.venv-wsl` (14 s)
- e2e_heads: PASS — Windows host + 2 WSL heads; Windows host stereo (1H→2 views); native heads inside WSL (macOS/Linux path)
- Host launches, display client spawns and registers (logs/display_display_client.out)

### Not done / follow-ups
- Manual GUI click-through by the author (the e2e drives the real code paths but not every widget)
- `generate_datasets.py` (1152 lines) left as is — single CLI tool, only the dataset-generation task touches it
