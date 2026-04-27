# File Structure

## Main Application (v3.7.3)

```
mndv.py                     # Qt host + ZMQ server + data management + UI
mndv_data.py                # Data management (pure functions): load, save, generate frames
mndv_zmq.py                 # ZMQHostThread: ROUTER server, queue-based send, WSL IP detection
mndv_constants.py           # Centralized constants and slider configs (SliderConfig)
mndv_utils.py               # ThrottledSender, AutoFPSController utilities
mndv_widgets.py             # Reusable UI: SliderWidget, GenericSliderHandler, create_slider_group()
mndv_cli.py                 # WSL render client (head_renderer) — Open3D offscreen rendering
mndv_cli_utils.py           # Client utilities: Frame, FrameManager, DirtyFlagsManager, CommandDispatcher
mndv_cli_starter.sh         # Helper script to launch WSL clients
display_client.py           # Unified sample display client (Windows, PyQt6) — kind-dispatched renderers
image_display_client.py     # Deprecated single-purpose display (kept as legacy template)
mndv_config.yml             # Host configuration (timing, defaults)
external/sample_display.py  # MuRS-side sample_display schema (read-only reference; MNDV does not import)
```

## Launch Scripts

```
m.bat                       # Windows cmd: activates conda env and starts mndv.py
m.sh                        # Git Bash: activates conda env and starts mndv.py
user_conda_path.bat         # (gitignored) Machine-local conda path override for m.bat
user_conda_path.sh          # (gitignored) Machine-local conda path override for m.sh
```

## Dataset Generation

```
generate_datasets.py        # Unified dataset generator (PCA, UMAP, FCN, CNN) — runs in mursvis_3.12
generate_datasets_torch.py  # PyTorch training/inference — runs in mursvis_3.14 via run_torch.bat
datasets_config.yml         # Dataset generation configuration (datasets, models, frame settings)
run_torch.bat               # Activates mursvis_3.14 and runs generate_datasets_torch.py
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

models/                     # Neural network weights (FCN/CNN)
  fcn_{name}_{dataset}.pt
  cnn_{name}_{dataset}.pt
```

## Runtime Directories

```
logs/                       # Host and client log files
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
  env_setup.md              # Environment setup for Windows, WSL, Mac
  file_structure.md         # This file
  datasets.md               # Dataset generator usage, config, examples
```

## Tasks

```
tasks/
  lessons.md                            # Accumulated lessons from corrections (AI self-improvement)
  todo_display_types_spec.md            # Per-display-client role + load contract (head_renderer, image_display)
  todo_dataset_generation_run.md        # Run ds generation for all trained models
  todo_field_modifiers.md               # Field offset modifiers (sub_layer0 done; verify pending)
  todo_platforms_deployment.md          # Mac test + pip packaging
  todo_synth_dataset_viz.md             # Diagnostic plots for MuRS imports
  todo_image_transfer_encoding.md       # (legacy)
  completed/                            # Archived completed todos (completed_YYYYMMDD_*.md)
```

## Claude Skills (slash commands)

```
.claude/commands/
  run_py.md     # /run_py  — how to run Python without conda activate
  task.md       # /task    — task management workflow
  lessons.md    # /lessons — self-improvement loop
  launch.md     # /launch  — help user run m.bat/m.sh
```
