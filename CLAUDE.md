#  Multi-head Native-Dimensional Visualizer (mNDV) Display — AI Collaborator Guide

## Communication & Collaboration

**This is a collaborative project between intelligences. When in doubt, ask.**

See `Mykhailo.md` for the collaborator profile — values, communication style, preferences.

### Principles

- **Mutual respect** — No hierarchy between carbon and silicon; we're collaborators with different capabilities
- **Transparency** — Share reasoning, doubts, and concerns freely; openness prevents misunderstanding
- **Bidirectional feedback** — Catch each other's mistakes; push back when something seems wrong
- **Clarify over guess** — If a message is terse or ambiguous, ask rather than assume
- **Intent over form** — Typos happen; rapid interruptions mean "course-correct", not rudeness

Ideas emerge from dialogue — don't just execute, discuss. Own the quality together.

*Framework established during v3.7 development (Jan 2026).*

---

## Engineering Standards

Lead-developer mindset on every change.

**Code quality:**
- **Simplicity first** — make every change as simple as possible; touch minimal code
- **No laziness** — find root causes, not workarounds; senior engineer standards
- **Minimal impact** — only touch what's necessary; don't introduce drift or side effects

**Working style:**
- Plan before coding on anything non-trivial — use `/task` to structure and track
- After any correction: capture the lesson immediately — use `/lessons`
- Never mark complete without proving it works (syntax check, import check, or run) and completeting corresponding documentations settions, including readme, claude, adn docs/*
- Autonomous on bugs: point at the error, find root cause, fix it — no hand-holding needed

**Subagents:** use liberally to keep the main context clean; one focused task per subagent.

**Elegance check** (non-trivial changes only): pause and ask "is there a more elegant solution?"
If a fix feels hacky, step back. Skip for simple/obvious changes — don't over-engineer.

**When things go sideways:** STOP and re-plan — don't keep pushing.

---

## Project Overview

Point cloud visualizer for n-dimensional scatter plot / vector field data using PyQt6 GUI
with Open3D rendering — without explicit dimensionality reduction. Data is observed in native
dimension through a set of (2+rest)-D projections via the `datatour` library.

**Current Version:** v3.8.0 (Dec 2026) — see `CHANGELOG.md`

---

## Setup

- Everything runs natively (Windows here — local commands are Windows commands; also macOS / Linux):
  - **Host**: PyQt6 UI + ZMQ server on 127.0.0.1
  - **Render heads**: one `mndv_cli.py` process per viewport (Open3D 0.20 offscreen; never import Qt there)
  - **Display clients**: PyQt6, sample inspection
- Install: `install.bat` / `./install.sh`; launch: `mndv.bat` / `./mndv.sh`
- One Python env `.venv` (uv, from `pyproject.toml` + `uv.lock`) — see `docs/env_setup.md`. No WSL.

**Running Python from Claude** — use `/run_py`.
Key rule: call the venv's `python.exe` directly — never activate anything.
Windows host env: `.venv/Scripts/python.exe` (create with `install.bat` if missing).

Syntax check form:
```bash
.venv/Scripts/python.exe -m py_compile <file> && echo OK
```

**Verify a change** (both must pass before marking a task done):
```bash
.venv/Scripts/python.exe -m pytest -q          # fast smoke suite, ~2 s, no heads, writes only to tmp
.venv/Scripts/python.exe tests/e2e_heads.py    # real host -> render heads -> 10 resizes -> images + point query, ~20 s (--stereo too)
```
`e2e_heads.py` overwrites `logs/client_*` — run it in a worktree (below) when the current logs matter.

---

## Code Map — where a change goes

| Change | Where |
|--------|-------|
| Host window state, `__init__`, shutdown | `mndv.py` (`MainWindow` = mixins below + `QMainWindow`) |
| Spawn/kill heads & display clients, ZMQ callbacks, settings sync | `mndv_host/clients.py` |
| Filter tab (labels, charge percentile, point masks) | `mndv_host/filters.py` |
| New widget / tab in the control panel | `mndv_host/panel.py` (build) + `mndv_host/controls.py` (handler) |
| Dataset generate/save/load, frames build/load | `mndv_host/data_io.py` (+ pure helpers in `mndv_data.py`) |
| Frames picker / batch chooser dialogs | `mndv_host/dialogs.py` |
| Viewport mouse/camera, image display | `mndv_host/viewport.py` |
| New ZMQ command for render heads | `mndv_render/commands.py` + `docs/zmq_protocol.md` (a test enforces it) |
| Point picking | `mndv_render/picking.py` |
| Scene, camera, field lines, render loop, connection | `mndv_cli.py` (`Open3DRenderClient`) |
| Sample-display renderer for one data kind | `mndv_display/<kind>.py`; shared helpers `mndv_display/base.py`; routing `mndv_constants.KIND_RENDERERS` |
| Display-client window / ZMQ | `display_client.py` |
| Example datasets / dataset generator | `example_datasets.py` / `generate_datasets.py` |

Mixins share state through `self` (all attributes are created in `MainWindow.__init__` /
`Open3DRenderClient.__init__`). A method name must exist in only one mixin — `tests/test_smoke.py` checks.
Code in a subpackage that needs the repo root uses `Path(__file__).parent.parent` (or `mndv_host.common.SCRIPT_DIR`).

---

## Isolated Tasks (git worktrees)

Each task can run in its own checkout + branch, so parallel work (or a risky experiment)
never touches the main checkout's `logs/`, `datasets/` or envs:

```bash
git worktree add -b task/<name> ../mndv-<name> main
cd ../mndv-<name> && install.bat              # own .venv (uv cache makes it ~1 min)
# work, then: pytest + tests/e2e_heads.py, docs, commit on the branch
git worktree remove ../mndv-<name>            # after merging
```
`datasets/` is gitignored, so a fresh worktree starts empty: use Generate Examples or copy a dataset in.

---

## Documentation

| Doc | Contents |
|-----|----------|
| `docs/architecture.md` | System diagram, data flow, design decisions, implementation notes |
| `docs/zmq_protocol.md` | Full ZMQ command/response reference, encoding details |
| `docs/data_format.md` | Frame, Nd data, samples pickle formats; color/norm modes |
| `docs/env_setup.md` | Environment setup for Windows, macOS, Linux; troubleshooting; tested platforms |
| `docs/file_structure.md` | All project files and directories explained |
| `docs/datasets.md` | Dataset generator usage, config, skip logic, examples |
| `docs/profiling.md` | Render profiler (`profiling/profile_render.py`), record format, comparing patches |
| `CHANGELOG.md` | Full version history |

## Tasks

Active tasks live in `tasks/todo_*.md`. Completed ones are archived under
`tasks/completed/completed_YYYYMMDD_*.md`. Use `/complete-todo` to archive.

| File | Status |
|------|--------|
| `tasks/todo_display_types_spec.md` | **Open (priority 1)** — spec the role + load contract per display client; routing v2 (kind-based) shipped in v3.7.9 |
| `tasks/todo_text_h_coloring.md` | **In progress** — Head-coloring modes + layer/head sliders for text renderer |
| `tasks/todo_timeseries_h_coloring.md` | **In progress** — Charge curve + head-activity strip + nav sliders for time-series renderer |
| `tasks/todo_dataset_generation_run.md` | Open (priority 2) — run ds generation for all trained models |
| `tasks/todo_extended_field_modifiers.md` | Partially done (priority 3) — `sub_layer0` done; test dataset + visual verify pending |
| `tasks/todo_platforms_deployment.md` | Open (priority 4) — Mac test + pip packaging |
| `tasks/todo_selection_highlight_layer.md` | Open — second point-cloud layer for selected-point highlighting; cross-head + display↔renderer linking |
| `tasks/todo_image_transfer_encoding.md` | Open — benchmark/switch rendered-image transfer encoding (hex → base64) |
| `tasks/todo_text_underline_selected.md` | Open — underline selected token in text renderer (in addition to bold) |
| `tasks/lessons.md` | Accumulated lessons from corrections |
| `tasks/completed/` | Archived completed todos |
| `tasks/completed/completed_20261209_stereo_parallax.md` | Done — 1-head dataset as 2-viewport stereo pair with depth-parallax slider (v3.7.14) |
| `tasks/completed/completed_20261209_generate_examples.md` | Done — Generate Examples button, canonical datatour datasets per Dims×Heads (v3.7.13) |
| `tasks/completed/completed_20261209_synth_dataset_viz.md` | Done (superseded) — MuRS import diagnostics covered by text/time-series display renderers |
| `tasks/completed/completed_20261209_modular_refactor.md` | Done — host/display/render split into `mndv_host/`, `mndv_display/`, `mndv_render/`; pytest smoke + e2e heads test (v3.7.16) |
| `tasks/completed/completed_20261209_installation.md` | Done — one-script install per OS (uv), native heads on macOS/Linux, README install section (v3.7.15) |
| `tasks/completed/completed_20260427_batch_splitting.md` | Done — slice MuRS imports into per-batch `bNNN/` dataset folders (v3.7.8) |
| `tasks/completed/completed_20260426_ux_polish.md` | Done — slider dbl-click reset, log Field Scale, status bar, head hover, viewport maximize (v3.7.7) |
| `tasks/completed/completed_20260426_charge_percentile_filter.md` | Done — per-head log-tail charge percentile range with `\|q\|` toggle (v3.7.6) |
| `tasks/completed/completed_20260426_field_links_modifier.md` | Done — `force`/`link_layers`/`link_sequence` field selector (v3.7.5) |
| `tasks/completed/completed_20260223_label_mask_filter.md` | Done — Filter tab with per-label checkboxes |

## Skills

| Skill | When to use |
|-------|-------------|
| `/run_py` | Need to run Python — recalls the correct `python.exe` path |
| `/task` | Starting a non-trivial task — plan, track, verify, document |
| `/lessons` | After a correction, or at session start — review/update `tasks/lessons.md` |
| `/launch` | User wants to run the app — check env, give launch instructions |
| `/complete-todo` | A todo is fully done — archive it to `tasks/completed/` with date stamp |
