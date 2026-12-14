# Environment Setup

**Short version:** `install.bat` (Windows) or `./install.sh` (macOS / Linux), then `mndv.bat` / `./mndv.sh`.
This page explains what the installers do, how to do it by hand, and how to fix common problems.

## How it fits together

All platforms run the same way, natively, from one environment `.venv`:

| Process | What | Count |
|---------|------|-------|
| Qt host UI (`mndv.py`) | window, controls, ZMQ server on `127.0.0.1` | 1 |
| Render heads (`mndv_cli.py`) | Open3D offscreen renderer, sends images to the host | 1 per viewport |
| Display clients (`display_client.py`) | sample inspection windows | per `mndv_config.yml` |

- One dependency list for all: `pyproject.toml` + `uv.lock` (Python 3.12, uv-managed interpreter, Open3D 0.20).
- Each head is its own process: no GIL contention between heads, Open3D runs one rendering engine per process,
  and a renderer crash cannot take down the UI. (On Windows Open3D also cannot be loaded into a process that
  already imported PyQt6 — the heads never import Qt.)
- Open3D 0.20 renders offscreen natively everywhere: Windows (Vulkan/OpenGL on the GPU driver), macOS (Metal),
  Linux (Vulkan; Mesa's lavapipe as software fallback). Earlier versions needed WSL on Windows — no longer.
- `pyproject.toml` sets `python-preference = "only-managed"`: uv always uses its own Python build.
  A conda or system interpreter can break the PyQt6 / Open3D wheels (e.g. conda's DLL search path on Windows).

## What the installers do

**`install.bat`** (Windows):
1. installs uv if missing (`%USERPROFILE%\.local\bin`);
2. removes a stale Linux-layout `.venv` left from the old WSL setup (and notes that `.venv-wsl` can be deleted);
3. `uv sync` → `.venv`, then `mndv_check.py --host --render`.

**`install.sh`** (macOS / Linux):
1. installs uv if missing (`~/.local/bin`);
2. macOS: `brew install libusb` if missing (the Open3D 0.20 wheel links Homebrew's libusb);
   Linux: apt-installs missing `libgomp1 libusb-1.0-0 libegl1 libgl1 libgl1-mesa-dri libvulkan1 mesa-vulkan-drivers
   libxcb-cursor0`; other distros get a warning listing the equivalents;
3. `uv sync`, then `mndv_check.py --host --render`.

Both are idempotent: re-run them after `git pull` to bring the environment in line with `uv.lock`.

## Manual setup

```bash
# in the repo root (install uv: https://docs.astral.sh/uv/getting-started/installation/)
uv sync
uv run python mndv_check.py          # --host / --render to check one side only
uv run python mndv.py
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
To work on a task without touching the main checkout's `logs/` / `datasets/`, use a git worktree — see CLAUDE.md "Isolated Tasks".

## Optional: UMAP env (UMAP projections, MNIST UMAP example)

`umap-learn` (with numba/llvmlite) is not in the main env. Like the torch env, it is a separate uv project in
`envs/umap/` (Python 3.12, own `.venv`, ~350 MB) that uv builds automatically on first use (~1 min), through
`umap_env.run_umap()`. Used by the *MNIST digits (UMAP)* example and by `umap` models in `generate_datasets.py`.
To prepare it up front:

```bash
uv run --project envs/umap python -c "import umap; print(umap.__version__)"
```

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `uv` not found right after installing it | Open a new terminal (PATH update) and re-run the installer |
| `DLL load failed while importing QtWidgets` | Env built on a conda/system Python: delete `.venv` and re-run the installer |
| Windows: `DLL load failed while importing pybind` (Open3D) | Open3D was imported after PyQt6 in the same process — import it first, or keep it in a separate process |
| macOS: `import open3d` fails with `Library not loaded: …/libusb-1.0.0.dylib` | `brew install libusb`; `install.sh` does this |
| Linux: `ImportError: libusb-1.0.so.0` | `sudo apt-get install libusb-1.0-0`; `install.sh` does this |
| Linux: render self-check `FAIL` | Install Vulkan + Mesa (`libvulkan1 mesa-vulkan-drivers`) and the GPU vendor's Vulkan driver, re-run |
| Linux: slow rendering | Check `logs/client_<id>.out` for `llvmpipe`: Open3D found no GPU Vulkan driver and renders on the CPU |
| Viewports stay blank | Check `logs/host.log`, `logs/client_<id>.log` and `logs/client_<id>.out` (raw output of each head) |
| Windows: occasional `Dropped frame re-rendered` in `logs/client_<id>.log` | Known Open3D 0.20 / Vulkan bug ([#7646](https://github.com/isl-org/Open3D/issues/7646)); the head re-renders (≤7×) or shows the previous frame. ~1-5% of renders, harmless — see `docs/profiling.md` |
| Head died, `More than 32 timers are not supported.` in `logs/client_<id>.out` | Fixed in v3.8.0 (old renderers are freed on resize); update |
| Port conflict | Host auto-increments the port (5555 → 5556 → …); see `logs/` |
| Left over from the WSL era | `.venv-wsl/` is unused — delete it |

## Tested

| Platform | Status |
|----------|--------|
| Windows 11 (NVIDIA RTX 5090) | ✓ install + self-check + host → 16 native heads, interactive sessions incl. resizes (Dec 2026, Open3D 0.20) |
| macOS (Apple Silicon) | ✓ `install.sh` + self-check + render client smoke test (Dec 2026, Open3D 0.20 / Metal); full GUI run to verify |
| Linux | install path updated for 0.20 (Vulkan); not yet re-tested on a native Linux GPU machine |

Main packages (from `uv.lock`): Python 3.12, NumPy 2.x, Open3D 0.20.0, PyQt6 6.x, pyzmq 27.x, datatour 0.2.10.
Render performance per machine/setup: `profiling/render_profile.json` (see `docs/profiling.md`).
