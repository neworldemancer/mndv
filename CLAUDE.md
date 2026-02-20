# NDV Display (Native-Dimensional Visualizer)

## Communication & Collaboration

**This is a collaborative project between intelligences. When in doubt, ask.**

See `Mykhailo.md` for the collaborator profile - values, communication style, and preferences.

### Principles

- **Mutual respect** - No hierarchy between carbon and silicon; we're collaborators with different capabilities
- **Transparency** - Openness prevents misunderstanding; share reasoning, doubts, and concerns freely
- **Bidirectional feedback** - Catch each other's mistakes; push back when something seems wrong
- **Clarify over guess** - If a message is terse or ambiguous, ask rather than assume
- **Intent over form** - Typos happen; rapid interruptions mean "course-correct", not rudeness

### In Practice

- Ask clarifying questions proactively
- Speak up if the collaborator is heading in a suboptimal direction
- Ideas emerge from dialogue - don't just execute, discuss
- Celebrate milestones; reflect on process
- Own the quality together

Good collaboration = clear communication + mutual feedback + shared respect.

*This framework was established during v3.7 development (Jan 2026) through reflection on what makes human-AI collaboration actually work.*

## Setup

- **We are on windows for the host (Qt GUI) and WSL for the Open3D render clients.**
- **Local commands are on Windows**, use accordingly or you get stuff like "/usr/bin/bash: line 1: move: command not found"
- On host - Always use py from conda **d:\development\miniforge3\condabin\conda.bat** env `mursvis_3.12`
- environments live in `d:\development\anaconda3\envs\`

## Project Overview

Point cloud visualizer for n-dimensional scatter plot/vector field data using PyQt6 GUI with Open3D rendering
without explicit dimensionality reduction - by observing data in native dimension - through a set of 
(2+rest)-D projections of original data.

**Current Version:** v3.7.3 (Feb 2026)

## Data Format

**XYZSC arrays**: Each point has 5 components:
- `x, y, z` - 3D position
- `s` - size/scale
- `c` - color (packed RGB integer: 0xRRGGBB)

Data is provided as a list of XYZSC arrays for animation/time-series visualization.

**Frame pickle format** (v3.6+): List of tuples, either:
- `(xyz, colors)` - Basic format (Nx3 positions, Nx3 RGB colors 0-1)
- `(xyz, colors, normals)` - With normals (Nx3 unit normal vectors)

**Nd data pickle format** (v3.7): Dict with keys:
- `version`: '3.7'
- `n_heads`, `n_samples`, `n_dims`: Metadata
- `heads`: List of {`points`: (S,d), `normals`: (S,d)} per head
- `labels`: Optional dict of label_name->list[int] - per-point array if "class" for coloring
- `colors`: Pre-computed color modes dict {mode_name: (S,3) RGB}

## Version History

### v3.4 - Working Reference (Single Window)
- **Status**: Working reference version
- Single Open3D window with PyQt6 controls
- Offscreen rendering captured to Qt widget
- Mouse controls: left-drag rotate, wheel zoom
- File: `vis_v3.4.py`

### v3.5 - Dead Branch (Multiport Investigation)
- **Status**: Abandoned
- Attempted multi-window via multiple Open3D instances
- Did not work due to Open3D limitations

### v3.6 - Remote Rendering with ZMQ
- **Status**: Superseded by v3.6.1
- Multi-viewport rendering via WSL clients

### v3.6.1 - NDV Display Release
- **Status**: Stable release (Jan 2026)
- Dynamic grid layout: 0-16 heads with auto-sized NxM grid
- Auto-detect WSL host IP from ipconfig (no manual configuration)
- Clients spawned on-demand when generating test data
- Rendering quality options: MSAA (1/2/4/8), AA, temporal AA, AO, SSCT, post-processing, shadows (PCF/VSM)
- Point index query via middle-click (ID map rendering with 24-bit encoding)
- Configurable test data generation: heads count and points count
- All UI settings synced to new clients on connection
- Files:
  - `mndv.py` - Windows Qt host (UI + ZMQ server)
  - `mndv_cli.py` - WSL render client (Open3D offscreen)
  - `mndv_cli_starter.sh` - Helper script to launch WSL clients

### v3.7 - N-Dimensional Visualization (datatour)
- **Status**: Release (Feb 2026)
- N-dimensional point cloud visualization via datatour projections
- Projects Nd points to animated 3D frame sequences
- Color modes: point_id, random, z_depth, label-based, one-vs-rest
- Normalization modes: center, cube (applied before projection)
- Pre-generates all norm projections for instant switching
- Save/Load Nd data files (pickle format)
- Structured dataset storage: `datasets/{dsname}/nd.pkl, samples.pkl, frames_info.pkl, frames_*/`
- Display clients: sample inspector for middle-click point queries
- UI tabs: Display, View, Data
- Auto-increment ZMQ port on bind failure (up to 1000 attempts)
- Auto FPS mode: next frame triggers immediately on render complete (max throughput)
- Files:
  - `mndv.py` - Windows Qt host with datatour integration
  - `mndv_data.py` - Data generation and I/O module
  - `mndv_constants.py` - Centralized constants and slider configs
  - `mndv_utils.py` - ThrottledSender, AutoFPSController utilities
  - `mndv_widgets.py` - Reusable SliderWidget, GenericSliderHandler
  - `mndv_cli.py` - WSL render client (head_renderer)
  - `mndv_cli_utils.py` - Client-side Frame, FrameManager, DirtyFlagsManager, CommandDispatcher
  - `image_display_client.py` - Display client for sample inspection
  - `mndv_cli_starter.sh` - Helper script to launch WSL clients
  - `m.bat` / `m.sh` - Quick launch scripts with env activation

## Architecture

```
Windows (Qt Host)                    WSL (Render Clients)
+------------------+                 +------------------+
| PyQt6 MainWindow |                 | head_renderer-0  |
|   +----------+   |    ZMQ ROUTER   |   Open3D         |
|   | Viewport0|<--+-----------------+-->OffscreenRender|
|   +----------+   |    /DEALER      +------------------+
|   | Viewport1|<--+----+            +------------------+
|   +----------+   |    |            | head_renderer-1  |
|   | Viewport2|<--+----+            |   Open3D         |
|   +----------+   |    |            +------------------+
|   | Viewport3|<--+----+            +------------------+
|   +----------+   |    |            | head_renderer-N  |
|   |ControlPnl|   |    |            +------------------+
+------------------+    |
                        |            Windows (Display Clients)
                        |            +------------------+
                        +----------->| display-image    |
                                     |   Sample viewer  |
                                     +------------------+
```

**Client Types:**
- `head_renderer-{id}` - WSL render clients for 3D visualization
- `display-{type}` - Display clients for auxiliary features (e.g., sample inspection)

**Data Flow (v3.7 - Pre-generated datasets):**
1. `generate_datasets.py` creates structured datasets in `datasets/{dsname}/`
2. Host loads nd.pkl, shows dialog to select frame configuration
3. Host sends LOAD_FRAMES_FILE pointing to `datasets/{dsname}/frames_{id}/h{head}_{norm}.pkl`
4. Render clients load frames, host sends camera/render commands
5. Clients render, return images via ZMQ
6. On middle-click: host queries point index, sends to display clients with sample data

**Data Flow (v3.7 - Custom data via Load button):**
1. Host loads nd.pkl from selected dataset directory
2. Host generates frames or allows user to select pre-generated frames from same dataset directory
3. Same flow as above from step 3
```

### ZMQ Protocol

**Naming convention:** Commands (host -> client) use UPPERCASE, responses (client -> host) use lowercase.

**Commands (Host -> Render Clients `head_renderer-*`):**
- `LOAD_FRAMES_FILE` - Load frames from pickle file (path relative to script)
- `SET_FRAME_INDEX` - Select which frame to display
- `SET_CAMERA` - Set camera distance/azimuth/elevation/center (supports pan)
- `SET_PROJECTION` - Toggle perspective/orthographic projection
- `SET_BACKGROUND` - Set background RGB
- `SET_POINT_SIZE` - Set point size
- `SET_COLOR_MODE` - Switch color mode
- `SET_SHOW_FIELD` - Toggle vector field display
- `SET_FIELD_SCALE` - Set field vector line length
- `SET_FIELD_COLOR` - Set field vector line color (grayscale)
- `SET_FIELD_LINE_WIDTH` - Set field vector line width
- `SET_RENDERING` - Configure rendering options (MSAA, AA, AO, shadows, post-processing)
- `QUERY_POINT` - Query point index at (x, y) via ID map render (middle-click)
- `RESIZE` - Resize render buffer
- `RENDER` - Request rendered image
- `PING` - Health check
- `QUIT` - Shutdown client

**Commands (Host -> Display Clients `display-*`):**
- `LOAD_SAMPLES` - Load samples file for inspection
- `CLEAR_SAMPLES` - Clear loaded samples
- `POINT_QUERY` - Show sample at given point index
- `QUIT` - Shutdown client

**Responses (Render Client -> Host):**
- `ok: true/false` - Command success
- `image_bytes` - Hex-encoded rendered image (for RENDER)
- `frame_count` - Number of loaded frames (for LOAD_FRAMES_FILE)
- `point_index` - Point index at queried location, -1 if background (for QUERY_POINT)

### Limitations

- **No transparency/alpha** - Point clouds use RGB only (no RGBA support, using own shader seems to require C++ extension compilation and then loading into Python)
- **Uniform point size** - All points share the same size (no per-point sizing, same as above)

### Known Issues / Workarounds

1. **Open3D OffscreenRenderer deletion crashes** - Old renderers are stashed in a list instead of deleted (small memory leak, acceptable for infrequent resizes)
2. **Render-in-flight gating** - Max one RENDER request per viewport in flight at a time to prevent queue overflow
3. **Line width too thin in orthographic mode** - Normal vector lines appear much thinner without perspective; scale line width by ~5x when using orthographic projection

## Environment Setup

**Windows (Qt Host):**
```bash
mamba create -n mursvis_3.12 --use-uv python==3.12 numpy pyqt6 open3d pyzmq

mamba create -n mursvis_3.14 --use-uv python==3.14 numpy
mamba activate mursvis_3.14
pip install torch torchvision
mamba deactivate
mamba activate mursvis_3.12  # default env for host and dataset generation
```

**WSL (Render Clients):**
```bash
cd /mnt/d/development/Transformer_MSU_scripts
uv sync
```

Tested versions (Jan 2026):
- Python 3.12. On windows host - other ones  don't work well with open3d
- NumPy 2.4.1
- Open3D 0.19.0
- PyQt6 6.x
- pyzmq 26.x


**MAC Users:**
- The host application should run on Mac with minor adjustments (e.g., using `python3` instead of `python`, adjusting paths, etc.)
- The render clients can run natively on same environment, hopefully same for torch for data generation

## Running NDV Display

```bash
# On Windows - starts Qt host (clients spawn dynamically)
# python mndv.py
#or even better just run 
m.bat
#or
m.sh
#which activates conda env and runs the app. 
# on windows it also ensures that the WSL is started before the app tries to query WSL router IP detection.

```

Usage:
1. Set number of heads (0-16) and points in the UI
2. Click "Test" to spawn clients and generate data
3. Clients connect and render automatically
4. Adjust rendering options, camera, etc.
5. Set heads to 0 and click "Test" to destroy all clients

## File Structure

```
# v3.7.3 - Main Application
mndv.py                     # Qt host + ZMQ server + data management
mndv_data.py                # Data management module (pure functions)
mndv_constants.py           # Centralized constants and slider configs (SliderConfig)
mndv_utils.py               # ThrottledSender, AutoFPSController utilities
mndv_widgets.py             # Reusable UI: SliderWidget, GenericSliderHandler, create_slider_group()
mndv_cli.py                 # WSL render client (head_renderer)
mndv_cli_utils.py           # Client utilities: Frame, FrameManager, DirtyFlagsManager, CommandDispatcher
image_display_client.py     # Display client for sample inspection
mndv_cli_starter.sh         # Helper script to launch WSL clients
mndv_config.yml             # Host configuration (timing, defaults)
m.bat                       # Quick launch (Windows cmd, activates conda)
m.sh                        # Quick launch (Git Bash, activates conda)
user_conda_path.bat         # (gitignored) Machine-local conda path for m.bat
user_conda_path.sh          # (gitignored) Machine-local conda path for m.sh

# Dataset Generation
generate_datasets.py        # Unified dataset generator (PCA, UMAP, FCN, CNN)
generate_datasets_torch.py  # PyTorch training (called via run_torch.bat)
datasets_config.yml         # Dataset generation configuration
run_torch.bat               # Activates torch env and runs training

# Dataset Storage Structure
datasets/
  {dsname}/                 # e.g., mnistz_pca10/
    ├── nd.pkl              # Nd data (points, fields, colors, labels)
    ├── samples.pkl         # Sample images for display client
    ├── frames_info.pkl     # Index: frames_id -> {n_rot, n_steps, n_heads}
    └── frames_00001/       # Pre-generated projection frames
        ├── h000_center.pkl
        └── h000_cube.pkl

# Runtime Directories
models/                  # Neural network weights for FCN/CNN
logs/                    # Host and client logs
temp/                    # Transient data (custom data frames)
```

## Architecture Decisions

**Why ZMQ + WSL?**
- Open3D's offscreen rendering works more reliably on Linux
- ZMQ provides clean message-passing between host and clients
- Decouples UI (Windows/Qt) from rendering (WSL/Open3D)

**Why render-in-flight gating?**
- Rapid mouse interactions can flood the command queue with RENDER requests
- RENDER is the most expensive command (rendering takes ~30-100ms), even a handful of rapid requests can cause backpressure and limit client responsiveness
- Single in-flight render per viewport prevents backpressure
- Other commands (SET_CAMERA, SET_FRAME_INDEX) can flow freely, updating the state for the next render without overwhelming the client
- Since change of renedered dataset (potentially millions of points) are also somewhat expensive, actual update is happening just before next render

## Implementation Notes

**Point size scaling:**
- UI slider range 1-300, divided by 15 for offscreen rendering (`actual_size = value / 15.0`)

**ZMQ queue optimization:**
- Throttling implemented for RENDER, SET_FRAME_INDEX commands
- Client applies state only before actual render
- Prevents flooding (~200 commands causes client hang)

**Point index query (ID map):**
- RGB encoding: `index = R + G*256 + B*65536` (24-bit = 16M points)
- Temporarily disables AA/MSAA/post-processing for accurate pixel lookup

**Vector filed:**
- Vectors per point can be provided in frame data
- Frame format: `(xyz, colors, normals)` or `(xyz, colors)` tuples
- LineSet geometry rebuilt on frame change when enabled

**Dataset structure:**
- Pre-generated datasets stored in `datasets/{dsname}/`
- Frame files: `frames_{id}/h{head}_{norm}.pkl` per head/norm combination
- `frames_info.pkl` indexes available n_rot/n_steps configurations
- Custom data frames generated on-demand to `temp/`

**ZMQ port auto-increment:**
- If default port (5555) is in use, automatically tries next port
- Up to 1000 attempts before failing
- `port_bound` signal notifies MainWindow of actual port for client spawning
- Display clients are spawned in `_on_port_bound` callback (not in `__init__`) to ensure they connect to the confirmed port

**Auto FPS animation mode:**
- Checkbox next to Auto Play; when checked it disables FPS slider
- Buffers incoming images, updates all viewports simultaneously when last arrives
- Triggers next frame immediately on completion (maximum throughput)
- Graceful flush of buffered images when toggling off

**ZMQ thread safety (v3.7.3):**
- `ZMQHostThread` public methods (`send_command`, `send_to_all`, `remove_client`, `stop`)
  only enqueue to a `queue.Queue`; no socket access from the main thread
- `_drain_outgoing()` runs at the top of every `run()` loop iteration and performs
  all actual sends
- `_client_count: int` (GIL-atomic) replaces cross-thread reads of `clients` dict
- Client count denominator = `num_heads + len(display_processes)` everywhere

**First-render correctness (v3.7.3):**
- `_render_all()` removed from `_load_norm_frames()`; render triggered only after
  settings are synced in `_on_response_received` (frame_count response path)

## Development History

- **v3.4**: Single-window reference with offscreen rendering
- **v3.5**: Failed multi-window attempt (Open3D limitations)
- **v3.6**: ZMQ client-server architecture, 2x2 viewport grid, camera controls, normal vectors
- **v3.6.1**: Dynamic heads, auto WSL IP, rendering options, point query, settings sync
- **v3.7**: Nd visualization via datatour, color/norm modes, data I/O, UI tabs
- **v3.7.1**: Improved UX, better dataset structure, sample datasets generation
- **v3.7.2**: Code modularization (constants, utils, widgets, cli_utils), common zoom, display client port fix
- **v3.7.3**: ZMQ thread-safety (queue-based send), client count denominator fix,
  first-render settings fixed (removed premature render before sync), orthographic
  default, sync-scale-on default, machine-local conda path override files
