# Environment Setup

**Short version:** `install.bat` (Windows) or `./install.sh` (macOS / Linux), then `mndv.bat` / `./mndv.sh`.
This page explains what the installers do, how to do it by hand, and how to fix common problems.

## How it fits together

| Component | Windows | macOS / Linux |
|-----------|---------|---------------|
| Qt host UI (`mndv.py`) + display clients | Windows, `.venv` | native, `.venv` |
| Open3D render heads (`mndv_cli.py`) | **WSL**, `.venv-wsl` (spawned via `mndv_cli_starter.sh`) | native, same `.venv` |

- One dependency list for all: `pyproject.toml` + `uv.lock` (Python 3.12, uv-managed interpreter).
- On Windows the same checkout is used from both sides (WSL sees it under `/mnt/c/...`), so the two
  environments live side by side: Windows owns `.venv`, WSL owns `.venv-wsl`
  (via `UV_PROJECT_ENVIRONMENT=.venv-wsl`, set by `install.sh` / `mndv.sh` when they detect WSL).
- Why WSL on Windows: the Open3D Windows wheels lack the offscreen (EGL headless) renderer.
- `pyproject.toml` sets `python-preference = "only-managed"`: uv always uses its own Python build.
  A conda or system interpreter can break the PyQt6 / Open3D wheels (e.g. conda's DLL search path on Windows).

## What the installers do

**`install.bat`** (Windows):
1. installs uv if missing (`%USERPROFILE%\.local\bin`);
2. removes a stale Linux-layout `.venv` (left from the pre-v3.7.15 layout where WSL used `.venv`);
3. `uv sync` → `.venv`, then `mndv_check.py --host`;
4. checks WSL is usable and runs `install.sh` inside WSL.

**`install.sh`** (macOS / Linux / WSL):
1. installs uv if missing (`~/.local/bin`);
2. Linux: apt-installs missing `libgomp1 libegl1 libgl1 libgl1-mesa-dri` (+ `libxcb-cursor0` for Qt on desktop Linux);
   other distros get a warning listing the equivalents;
3. WSL: selects `.venv-wsl`, warns if `/etc/wsl.conf` lacks the `metadata` mount option;
4. `uv sync`, then `mndv_check.py` (`--render` in WSL, `--host --render` elsewhere).

Both are idempotent: re-run them after `git pull` to bring the environments in line with `uv.lock`.

## Manual setup

```bash
# any OS, in the repo root (install uv: https://docs.astral.sh/uv/getting-started/installation/)
uv sync
uv run python mndv_check.py          # --host / --render to check one side only
uv run python mndv.py

# Windows: additionally, inside WSL, in the same directory
UV_PROJECT_ENVIRONMENT=.venv-wsl uv sync
UV_PROJECT_ENVIRONMENT=.venv-wsl uv run python mndv_check.py --render
```

## Legacy conda setup (optional)

If `.venv` does not exist but `user_conda_path.bat` / `user_conda_path.sh` (gitignored) does,
`mndv.bat` / `mndv.sh` activate that conda env instead, e.g.:

```batch
call C:\Users\YourName\miniforge3\condabin\conda.bat activate mursvis_3.12
```

## Optional: PyTorch env (FCN/CNN dataset generation)

Only needed for FCN/CNN models in `generate_datasets.py`; not for visualization. It is a separate uv project in
`envs/torch/` (Python 3.14, own `.venv`, CUDA 12.8 torch on Windows/Linux, MPS on macOS) that uv builds
automatically on first use. To prepare / check it up front:

```bash
uv run --project envs/torch python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Development & tests

`uv sync` also installs the `dev` group (pytest).

```bash
uv run pytest                         # fast smoke suite (no render heads, writes only to tmp)
uv run python tests/e2e_heads.py      # host -> real render heads -> images; --stereo for the 2-view path
```
In WSL prefix with `UV_PROJECT_ENVIRONMENT=.venv-wsl`. To work on a task without touching the main
checkout's `logs/` / `datasets/`, use a git worktree — see CLAUDE.md "Isolated Tasks".

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `install.bat`: "WSL with a Linux distribution is required" | Admin terminal: `wsl --install -d Ubuntu-24.04`, reboot, open Ubuntu once, re-run |
| `uv` not found right after installing it | Open a new terminal (PATH update) and re-run the installer |
| `DLL load failed while importing QtWidgets` | Env built on a conda/system Python: delete `.venv` and re-run the installer |
| Render self-check `FAIL` / segfault on Linux | Install OpenGL/EGL + Mesa drivers (`libegl1 libgl1 libgl1-mesa-dri`), re-run |
| `libEGL warning: DRI3 error` in WSL | Harmless |
| Viewports stay blank on Windows | Check `logs/host.log`, `logs/client_<id>.log` and `logs/client_<id>.out` (raw output, incl. starter errors); re-run `install.bat` (creates `.venv-wsl`) |
| WSL venv creation / permission errors on `/mnt/c` | Add to `/etc/wsl.conf`: `[automount]` `options = "metadata,umask=22,fmask=11"`, then `wsl --shutdown` |
| Port conflict | Host auto-increments the port (5555 → 5556 → …); see `logs/` |

## Tested

| Platform | Status |
|----------|--------|
| Windows 11 + WSL2 Ubuntu 24.04 (NVIDIA) | ✓ install + self-check + head spawn (Dec 2026) |
| Linux (native spawn path, exercised inside WSL) | ✓ head spawn + render |
| macOS (Apple Silicon) | **untested** — Open3D offscreen rendering on macOS to be verified |

Main packages (from `uv.lock`): Python 3.12, NumPy 2.x, Open3D 0.19.0, PyQt6 6.x, pyzmq 27.x, datatour 0.2.10.
