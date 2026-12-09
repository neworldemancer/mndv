# Installation & Launch Rework (article release)

**Status**: Done (Win+WSL verified; macOS pending author test — tracked in `todo_platforms_deployment.md`)
**Date**: 2026-12-09
**Trigger**: Medium article "Developing higher-dimensional intuition" links readers here; README must
get a new user from `git clone` to a running app with one script per OS.

## Findings (current state)

- **Two env managers**: conda `mursvis_3.12` on Win host (`m.bat`/`m.sh`, hardcoded `d:\development\miniforge3`
  fallback), uv in WSL (`mndv_cli_starter.sh`). Docs describe both, partly stale (`Transformer_MSU_scripts` path,
  README version v3.7.3).
- **`pyproject.toml` is incomplete**: lists numpy/open3d/pyqt6/pyzmq only. Code also imports `datatour`, `pyyaml`,
  `matplotlib`, `scikit-learn`, `umap-learn`, `scipy`, `Pillow` (+ `torch`, `murs` in generator-only scripts).
  `requires-python = ">=3.10"` but Open3D needs <=3.12; `readme = "README.md"` but file is `readme.md` (breaks on case-sensitive FS).
- **Mac/Linux is broken in code, not just docs**: `mndv.py` head spawn always runs `wsl bash .../mndv_cli_starter.sh`
  with `subprocess.CREATE_NEW_PROCESS_GROUP` (Windows-only attr -> AttributeError on POSIX).
  `mndv_zmq.get_wsl_host_ip()` calls `ipconfig`; on Linux -> FileNotFoundError, but `ZMQHostThread.__init__` catches only RuntimeError.
- **WSL path** built by string munging (`/mnt/<drive>/...`) — breaks with custom automount root; `wslpath` is the robust way.
- **Shared .venv hazard**: Win host and WSL share one checkout via /mnt — a plain `uv sync` on both sides would fight over `.venv/`.
- `run_torch.bat` hardcodes conda path; torch env is optional (FCN/CNN dataset gen only).

## Proposed design

One source of truth = `pyproject.toml` + `uv.lock`; uv everywhere (no conda required).

| OS | Install | Launch |
|----|---------|--------|
| Windows (+WSL renderers) | `install.ps1` (or `install.bat` wrapper) | `mndv.bat` |
| macOS / Linux | `./install.sh` | `./mndv.sh` |

- `install.ps1`: install uv if missing -> `uv sync` (host, `.venv`) -> check WSL distro exists (if not: print
  `wsl --install` instructions, stop; no silent admin actions) -> `wsl bash install.sh --wsl`.
- `install.sh`: install uv if missing -> on WSL: `apt` deps (libgomp1, mesa/EGL), check /etc/wsl.conf metadata
  option (warn + print fix, don't auto-edit sudo files unless asked), `UV_PROJECT_ENVIRONMENT=.venv-wsl uv sync`;
  on mac/linux: plain `uv sync`.
- Both end with a smoke test (`--check`: imports + Open3D offscreen render of 1 frame), printing a clear OK/FAIL.
- `mndv.bat`/`mndv.sh` = `uv run python mndv.py`. Keep `m.bat`/`m.sh` as thin aliases (or remove — ask).
- `user_conda_path.*` override: keep as optional fallback for conda users, or drop (ask).

## Steps

- [x] 1. `pyproject.toml`: full deps, `requires-python = ">=3.10,<3.13"`, extras `[torch]`/`[murs]`; fix readme name; re-lock
- [x] 2. Code: platform-aware head spawn in `mndv.py` (Windows -> wsl starter; POSIX -> native `mndv_cli_starter.sh` / `sys.executable mndv_cli.py`, no Windows-only flags)
- [x] 3. Code: `get_wsl_host_ip` only on win32; WSL path via `wslpath`
- [x] 4. `mndv_cli_starter.sh`: use `.venv-wsl` in WSL mode; don't hard-source `~/.local/bin/env` if uv already on PATH
- [x] 5. `install.ps1` (+ `install.bat` wrapper for double-click / ExecutionPolicy), `install.sh`
- [x] 6. `mndv.bat` / `mndv.sh` launchers; decide fate of `m.*`, `user_conda_path.*`, `run_torch.bat`
- [x] 7. Smoke test entry (`--check`)
- [x] 8. README: Installation section first (3 lines per OS + prerequisites + troubleshooting link), bump version, link to article
- [x] 9. Rewrite `docs/env_setup.md` (manual install, WSL GPU notes, troubleshooting); update `file_structure.md`, CLAUDE.md, CHANGELOG
- [x] Verify (Win+WSL, Linux path via WSL; macOS → author): fresh clone on Win11+WSL (clean venvs), Mac (Apple Silicon), Linux native — install + Test button with 4 heads

## Open questions / risks

- Is the GitHub repo public / what clone URL goes in README?
- Drop conda entirely, or keep it as documented alternative?
- Mac: Open3D wheels for arm64/py3.12 exist (0.19), but **OffscreenRenderer on macOS** must be verified — historically headless rendering was EGL/Linux-only. Need a Mac to test (todo_platforms_deployment.md).
- Linux headless/Wayland: may need `EGL`/OSMesa packages — document per distro, don't automate beyond apt.
- Windows host without WSL at all: could heads render natively on Windows? (Open3D offscreen on Windows was why WSL is used — confirm still true; if not, WSL becomes optional, big simplification.)
- Optional: pip/pipx-installable package later (`todo_platforms_deployment.md`) — out of scope here.

## Decisions (2026-12-09, with author)
- Mac/Linux use the same Open3D as WSL (one `pyproject.toml`/`uv.lock`); heads run natively there.
- Conda only existed to let Windows host + WSL envs share one dir → replaced by `.venv` (Win) / `.venv-wsl` (WSL).
  `user_conda_path.*` still honoured when `.venv` is absent.
- WSL stays for Windows: Open3D Windows wheels lack the offscreen renderer.
- Repo goes public right before the article; README already uses https://github.com/neworldemancer/mndv.git.

### Review
- Added: `install.bat`, `install.sh`, `mndv.bat`, `mndv.sh`, `mndv_check.py`, `.python-version`, `uv.lock` (to commit).
- Changed: `pyproject.toml` (full deps, py<3.13, `python-preference = "only-managed"`), `mndv.py` (platform-aware spawn,
  `SCRIPT_DIR`), `mndv_zmq.py` (`to_wsl_path`, Windows-only IP detection), `mndv_cli_starter.sh` (WSL-only, `.venv-wsl`),
  `m.bat`/`m.sh` → aliases, `.gitattributes` (bat CRLF), `.gitignore`, git +x on *.sh; README, env_setup, file_structure,
  datasets, CHANGELOG v3.7.15, CLAUDE.md, /run_py /launch /task.
- Bugs found by the self-check: (1) uv picked miniforge base Python → PyQt6 DLL load failure → fixed with managed Python;
  (2) Open3D OffscreenRenderer destructor segfaults at exit → check keeps it alive + `os._exit`.
- Verified by: `install.bat` end-to-end on clean envs (host imports + WSL EGL render, exit 0, idempotent re-run);
  host→WSL head spawn integration test (REGISTER + QUIT); POSIX native spawn test inside WSL; `mndv.bat` launch smoke
  (window up 15 s, display client registered); py_compile; `bash -n` all .sh.
- Open issues: macOS untested (Open3D offscreen on macOS); head stdout goes to an unread PIPE (pre-existing,
  could block a very chatty head — client also logs to file); `run_torch.bat` still conda `mursvis_3.14` (optional);
  `.claude/settings.local.json` allow-rules still name the conda python (not touched).
