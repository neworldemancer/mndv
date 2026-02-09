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

## Project Overview

Point cloud visualizer for n-dimensional scatter plot/vector field data using PyQt6 GUI with Open3D rendering
without explicit dimensionality reduction - by observing data in native dimension - through a set of 
(2+rest)-D projections of original data.

**Current In-development Version:** v3.7 Development (Jan 2026)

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
- **Status**: Development (Jan-Feb 2026)
- N-dimensional point cloud visualization via datatour projections
- Projects Nd points to animated 3D frame sequences
- Color modes: point_id, random, z_depth, label-based, one-vs-rest
- Normalization modes: none, center, std, sphere, cube (applied before projection)
- Pre-generates all norm projections for instant switching
- Save/Load Nd data files (pickle format)
- UI tabs: Display, View, Data
- Auto-increment ZMQ port on bind failure (up to 1000 attempts)
- Auto FPS mode: next frame triggers immediately on render complete (max throughput)
- Files:
  - `mndv.py` - Windows Qt host with datatour integration
  - `mndv_data.py` - Data generation and I/O module
  - `mndv_cli.py` - WSL render client
  - `mndv_cli_starter.sh` - Helper script to launch WSL clients
  - `m.bat` / `m.sh` - Quick launch scripts with env activation

## Architecture

```
Windows (Qt Host)                    WSL (Render Clients)
+------------------+                 +------------------+
| PyQt6 MainWindow |                 | Client 0         |
|   +----------+   |    ZMQ ROUTER   |   Open3D         |
|   | Viewport0|<--+-----------------+-->OffscreenRender|
|   +----------+   |    /DEALER      +------------------+
|   | Viewport1|<--+----+            +------------------+
|   +----------+   |    |            | Client 1         |
|   | Viewport2|<--+----+            |   Open3D         |
|   +----------+   |    |            +------------------+
|   | Viewport3|<--+----+            +------------------+
|   +----------+   |                 | Client 2, 3...   |
|   |ControlPnl|   |                 +------------------+
+------------------+

Data Flow (v3.6.1):
1. Host generates frames, writes to temp/frames_h{i}.pkl (per head)
2. Host sends LOAD_FRAMES_FILE command (relative path)
3. Clients load pickle, store frames locally
4. Host sends camera/render commands
5. Clients render, return image bytes via ZMQ

Data Flow (v3.7 - Nd visualization):
1. Host loads/generates Nd data (points, normals, colors)
2. For each norm mode: normalize Nd data, project via datatour, save frames
3. Frame files: temp/frames_h{head}_{norm}.pkl
4. Host sends LOAD_FRAMES_FILE for selected norm mode
5. Norm change = load different file (instant), color change = regenerate all
```

### ZMQ Protocol

Commands (Host -> Client):
- `LOAD_FRAMES_FILE` - Load frames from pickle file (path relative to script)
- `SET_FRAME_INDEX` - Select which frame to display
- `SET_CAMERA` - Set camera distance/azimuth/elevation/center (supports pan)
- `SET_PROJECTION` - Toggle perspective/orthographic projection
- `SET_BACKGROUND` - Set background RGB
- `SET_POINT_SIZE` - Set point size
- `SET_SHOW_NORMALS` - Toggle normal vector visualization
- `SET_NORMAL_SIZE` - Set normal line length multiplier
- `SET_NORMAL_COLOR` - Set normal line grayscale color
- `SET_LINE_WIDTH` - Set normal line width
- `SET_RENDERING` - Configure View rendering options (MSAA, AA, AO, shadows, post-processing)
- `QUERY_POINT` - Query point index at (x, y) via ID map render (middle-click)
- `RESIZE` - Resize render buffer
- `RENDER` - Request rendered image
- `QUIT` - Shutdown client

Responses (Client -> Host):
- `ok: true/false` - Command success
- `image_bytes` - Hex-encoded rendered image (for RENDER)
- `frame_count` - Number of loaded frames (for LOAD_FRAMES_FILE)
- `point_index` - Point index at queried location, -1 if background (for QUERY_POINT)

### Limitations

- **No transparency/alpha** - Point clouds use RGB only (no RGBA support)
- **Uniform point size** - All points share the same size (no per-point sizing)
- **Point size range** - 1-300 (scaled by /15 for offscreen rendering)

### Known Issues / Workarounds

1. **Open3D OffscreenRenderer deletion crashes** - Old renderers are stashed in a list instead of deleted (small memory leak, acceptable for infrequent resizes)
2. **Render-in-flight gating** - Max one RENDER request per viewport in flight at a time to prevent queue overflow
3. **Line width too thin in orthographic mode** - Normal vector lines appear much thinner without perspective; scale line width by ~5x when using orthographic projection

## Environment Setup

**Windows (Qt Host):**
```bash
mamba create -n mursvis_3.12 --use-uv python==3.12 numpy pyqt6 open3d pyzmq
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

## Running NDV Display

```bash
# On Windows - starts Qt host (clients spawn dynamically)
python mndv.py
```

Usage:
1. Set number of heads (0-16) and points in the UI
2. Click "Test" to spawn clients and generate data
3. Clients connect and render automatically
4. Adjust rendering options, camera, etc.
5. Set heads to 0 and click "Test" to destroy all clients

## File Structure

```
# v3.6.1 Release
mndv.py                  # Qt host with ZMQ server (release)
mndv_cli.py              # WSL render client (release)
mndv_cli_starter.sh      # Helper script to launch WSL client

# v3.7 Release
mndv.py              # Qt host with datatour integration
mndv_data.py         # Data generation and I/O module
mndv_cli.py          # WSL render client (same as v3.6.1)
mndv_cli_starter.sh  # Helper script to launch WSL clients
m.bat                # Quick launch (Windows cmd, activates conda)
m.sh                 # Quick launch (Git Bash, activates conda)

# Runtime
temp/frames_h*.pkl       # v3.6: Frame data per head
temp/frames_h*_*.pkl     # v3.7: Frame data per head and norm mode
logs/log_cl_*.log        # Client & server logs for debugging
```

## Architecture Decisions

**Why ZMQ + WSL?**
- Open3D's offscreen rendering works more reliably on Linux
- ZMQ provides clean message-passing between host and clients
- Decouples UI (Windows/Qt) from rendering (WSL/Open3D)

**Why render-in-flight gating?**
- Rapid mouse interactions can flood the command queue
- Single in-flight render per viewport prevents backpressure
- Other commands (SET_CAMERA, SET_FRAME_INDEX) can flow freely

**Why normals from data (not auto-estimated)?**
- User controls the normal vectors for their specific data
- Avoids expensive KDTree computation on every frame
- More accurate normals for domain-specific visualizations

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

**Normal vectors:**
- Normals provided in frame data (NOT auto-estimated)
- Frame format: `(xyz, colors, normals)` tuples - backward compatible with `(xyz, colors)`
- LineSet geometry rebuilt on frame change when enabled

**Multi-head data generation:**
- Generates separate `temp/frames_h{i}.pkl` per head
- Each head has rotated point distribution for visual distinction

**ZMQ port auto-increment:**
- If default port (5555) is in use, automatically tries next port
- Up to 1000 attempts before failing
- `port_bound` signal notifies MainWindow of actual port for client spawning

**Auto FPS animation mode:**
- Checkbox next to Auto Play; disables FPS slider when enabled
- Buffers incoming images, updates all viewports simultaneously when last arrives
- Triggers next frame immediately on completion (maximum throughput)
- Graceful flush of buffered images when toggling off

## Development History

- **v3.4**: Single-window reference with offscreen rendering
- **v3.5**: Failed multi-window attempt (Open3D limitations)
- **v3.6**: ZMQ client-server architecture, 2x2 viewport grid, camera controls, normal vectors
- **v3.6.1**: Dynamic heads, auto WSL IP, rendering options, point query, settings sync
- **v3.7**: Nd visualization via datatour, color/norm modes, data I/O, UI tabs
