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

**Current Version:** v3.7.9 (Apr 2026) — see `CHANGELOG.md`

---

## Setup

- **Host**: Windows (PyQt6 UI + ZMQ server) — local commands are Windows commands
- **Render clients**: WSL (Open3D offscreen rendering)
- **Display clients**: Windows (PyQt6, sample inspection)
- Python env: `mursvis_3.12` — see `docs/env_setup.md` for full setup

**Running Python from Claude** — use `/run_py`.
Key rule: use the direct `python.exe` path — never `conda activate`.
Path from `user_conda_path.bat` (gitignored, machine-local):
`{conda_root}\envs\mursvis_3.12\python.exe`
On this machine: `C:/Users/Mykhailo/miniforge3/envs/mursvis_3.12/python.exe`

Auto-approved syntax check form:
```bash
C:/Users/Mykhailo/miniforge3/envs/mursvis_3.12/python.exe -m py_compile <file> && echo OK
```

---

## Documentation

| Doc | Contents |
|-----|----------|
| `docs/architecture.md` | System diagram, data flow, design decisions, implementation notes |
| `docs/zmq_protocol.md` | Full ZMQ command/response reference, encoding details |
| `docs/data_format.md` | Frame, Nd data, samples pickle formats; color/norm modes |
| `docs/env_setup.md` | Environment setup for Windows, WSL, Mac; tested versions |
| `docs/file_structure.md` | All project files and directories explained |
| `docs/datasets.md` | Dataset generator usage, config, skip logic, examples |
| `CHANGELOG.md` | Full version history |

## Tasks

Active tasks live in `tasks/todo_*.md`. Completed ones are archived under
`tasks/completed/completed_YYYYMMDD_*.md`. Use `/complete-todo` to archive.

| File | Status |
|------|--------|
| `tasks/todo_generate_examples.md` | **Open** — "Generate Examples" button: build canonical `datatour` example datasets (layers/rotation-field/charge) per Dims×Heads |
| `tasks/todo_display_types_spec.md` | **Open (priority 1)** — spec the role + load contract per display client; routing v2 (kind-based) shipped in v3.7.9 |
| `tasks/todo_text_h_coloring.md` | **In progress** — Head-coloring modes + layer/head sliders for text renderer |
| `tasks/todo_timeseries_h_coloring.md` | **In progress** — Charge curve + head-activity strip + nav sliders for time-series renderer |
| `tasks/todo_dataset_generation_run.md` | Open (priority 2) — run ds generation for all trained models |
| `tasks/todo_field_modifiers.md` | Partially done (priority 3) — `sub_layer0` done; test dataset + visual verify pending |
| `tasks/todo_platforms_deployment.md` | Open (priority 4) — Mac test + pip packaging |
| `tasks/todo_synth_dataset_viz.md` | Open — diagnostic plots for MuRS imports (scalar field, labels, sequence) |
| `tasks/todo_selection_highlight_layer.md` | Open — second point-cloud layer for selected-point highlighting; cross-head + display↔renderer linking |
| `tasks/todo_text_underline_selected.md` | Open — underline selected token in text renderer (in addition to bold) |
| `tasks/lessons.md` | Accumulated lessons from corrections |
| `tasks/completed/` | Archived completed todos |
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
