# File Structure

## Main Application (v3.8.0)

```
mndv.py                     # Host entry: config, logger, MainWindow (__init__/closeEvent) composed of mndv_host mixins
mndv_data.py                # Data management (pure functions): load, save, generate frames
mndv_zmq.py                 # ZMQHostThread: ROUTER server on 127.0.0.1, queue-based send
mndv_constants.py           # Centralized constants and slider configs (SliderConfig)
mndv_utils.py               # ThrottledSender, AutoFPSController utilities
mndv_widgets.py             # Reusable UI: SliderWidget, GenericSliderHandler, create_slider_group()
mndv_cli.py                 # Render head entry (head_renderer): one process per viewport — Open3DRenderClient: scene, camera, field lines, render loop
mndv_cli_utils.py           # Client utilities: Frame, FrameManager, DirtyFlagsManager, CommandDispatcher, hard_exit
mndv_check.py               # Installation self-check (imports, Open3D offscreen render)
display_client.py           # Unified sample display client (PyQt6): window, ZMQ thread, kind -> renderer dispatch
image_display_client.py     # Deprecated single-purpose display (kept as legacy template)
mndv_config.yml             # Host configuration (timing, defaults)
external/sample_display.py  # MuRS-side sample_display schema (read-only reference; mNDV does not import)
```

## Packages (v3.7.16 split — one concern per module; see CLAUDE.md "Code Map")

```
mndv_host/                  # Host building blocks, mixed into mndv.MainWindow
  common.py                 #   paths (SCRIPT_DIR = repo root), 'host' logger, child .out helpers
  dialogs.py                #   DatasetDialog (frames picker), BatchChoiceDialog, ExamplesDialog (Generate Examples chooser)
  viewport.py               #   ViewportWidget (one head's image + mouse camera control)
  clients.py                #   ClientsMixin: spawn/kill heads + display clients, ZMQ callbacks, settings sync
  filters.py                #   FiltersMixin: Filter tab, charge percentile, point masks
  panel.py                  #   PanelMixin: builds the control panel
  controls.py               #   ControlsMixin: slider/checkbox handlers, maximize, animation
  data_io.py                #   DataMixin: generate/save/load datasets, build/load frames
mndv_display/               # Display-client renderers, one per data kind
  base.py                   #   BaseRenderer + npz / nd.pkl loaders
  generic.py, tabular.py, text.py, timeseries.py
mndv_render/                # Render-head building blocks, mixed into mndv_cli.Open3DRenderClient
  commands.py               #   CommandsMixin: ZMQ command handlers (_cmd_*) + registration
  picking.py                #   PickingMixin: screen-space point query
```

## Tests

```
tests/test_smoke.py         # pytest (~2 s): imports, mixin shadowing, kind routing, ZMQ commands vs docs, dataset build/load
tests/e2e_heads.py          # host -> real render heads -> resizes -> images + point query
```

## Install & Launch Scripts

```
install.bat                 # Windows installer: uv, uv sync (.venv), self-check
install.sh                  # macOS / Linux installer: uv, system libs (libusb, Vulkan/Mesa), uv sync, self-check
mndv.bat                    # Windows launcher (uv run python mndv.py)
mndv.sh                     # macOS / Linux launcher
m.bat, m.sh                 # Short aliases for mndv.bat / mndv.sh
pyproject.toml, uv.lock     # Single dependency spec for all platforms
.python-version             # Python 3.12 pin for uv
.venv/                      # (gitignored) The one environment (host, render heads, display clients)
user_conda_path.bat/.sh     # (gitignored, optional) Legacy conda env used when .venv is absent
```

## Profiling

```
profiling/profile_render.py # Render-head benchmark (render / frame-switch+render) with system info -> JSON
profiling/render_profile.json  # Permanent profiling history (pretty JSON list, one record per run) — see docs/profiling.md
profiling/dropped_frames_report.json  # Dropped (all-zero) frame stats from real 16-head sessions, Open3D 0.20 / Vulkan (pretty JSON)
```

## Dataset Generation

```
generate_datasets.py        # Unified dataset generator (PCA, UMAP, FCN, CNN, CVAE) — runs in the main `.venv` (FCN/CNN/CVAE via `envs/torch`, UMAP via `envs/umap`)
generate_datasets_torch.py  # PyTorch training/inference — runs in envs/torch via `uv run --project envs/torch`
datasets_config.yml         # Dataset generation configuration (datasets, models, frame settings)
envs/torch/                 # Isolated torch env: pyproject.toml, uv.lock, .python-version (3.14), .venv/ (gitignored)
umap_env.py                 # run_umap(): UMAP in envs/umap via `uv run --project envs/umap` (also the script it runs there)
envs/umap/                  # Isolated UMAP env (umap-learn + numba): pyproject.toml, uv.lock, .python-version (3.12), .venv/ (gitignored)
example_datasets.py         # Generate Examples: catalog (EXAMPLES), example_plan() for the chooser dialog, generate_example_datasets()
```

## Dataset Storage

```
datasets/
  {dsname}/                 # Flat dataset (e.g., mnistz_pca10/)
    ├── nd.pkl              # Nd data (points, fields, colors, labels)
    ├── samples.npz         # Namespaced sample_display_* schema (preferred)
    ├── samples.pkl         # Legacy sample images (still accepted by host)
    ├── frames_info.pkl     # Index: frames_id -> {n_rot, n_steps, n_heads}
    └── frames_00001/       # Pre-generated projection frames
        ├── h000_center.pkl # Head 0, center normalization
        └── h000_cube.pkl   # Head 0, cube normalization

  {dsname}/                 # Batch container (no top-level nd.pkl)
    ├── b000/               # First batch sub-dataset (full flat layout)
    │   ├── nd.pkl
    │   └── samples.npz     # Sliced from source samples.npz
    └── b001/ ...

models/                     # Neural network weights (FCN/CNN/CVAE)
  fcn_{name}_{dataset}.pt
  cnn_{name}_{dataset}.pt
  cvae_{name}_{dataset}.pt
```

## Runtime Directories

```
logs/                       # host.log, client_<id>.log, log_display_<name>.log (loggers, file only)
                            # client_<id>.out, display_<name>.out: raw stdout/stderr of each child (native warnings, crashes)
temp/                       # Transient frame data (custom data, generated on Load)
```

## Documentation

```
README.md                   # User-facing overview
CLAUDE.md                   # AI collaborator instructions and project context
CHANGELOG.md                # Version history
Mykhailo.md                 # Collaborator profile

docs/
  architecture.md           # System diagram, data flow, design decisions, implementation notes
  zmq_protocol.md           # Full ZMQ command/response reference
  data_format.md            # Frame, Nd data, samples pickle formats; color/norm modes
  env_setup.md              # Environment setup for Windows, macOS, Linux
  file_structure.md         # This file
  datasets.md               # Dataset generator usage, config, examples
  profiling.md              # Render profiler usage and record format
  img/architecture.svg      # Architecture diagram (processes, modules, ZMQ messages, dataset files)
```

## Tasks

```
tasks/
  lessons.md                            # Accumulated lessons from corrections (AI self-improvement)
  todo_*.md                             # Open tasks — each lists the modules it touches (see CLAUDE.md Tasks table)
  completed/                            # Archived completed todos (completed_YYYYMMDD_*.md)
```

## Claude Skills (slash commands)

```
.claude/commands/
  run_py.md     # /run_py  — how to run Python without conda activate
  task.md       # /task    — task management workflow
  lessons.md    # /lessons — self-improvement loop
  launch.md     # /launch  — help user install / run mndv.bat / mndv.sh
```
