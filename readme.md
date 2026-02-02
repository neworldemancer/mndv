# NDV Display (Native-Dimensional Visualizer)

Point cloud visualizer for native-dimensional scatter plot data using PyQt6 GUI with Open3D rendering.

**Current Version:** v3.6.1 Release (Jan 2026)

## Versions

| Version | Status | Description                                                                |
|---------|--------|----------------------------------------------------------------------------|
| v3.4    | Working reference | Single window, single Open3D instance                                      |
| v3.5    | Dead branch | Multiport investigation (abandoned)                                        |
| v3.6    | **Release** | Multi-viewport via ZMQ + WSL remote rendering                              |
| v3.6.1  | **Release** | NDV Display - dynamic heads, auto WSL IP, rendering options                |
| v3.7    | **Release** | Incorporate Datatour-based nd->3d projections, data IO, improved usability |

## Data Format

**XYZSC arrays**: each point has 5 components:
- `x, y, z` - 3D position
- `s` - size
- `c` - color (packed RGB integer: `0xRRGGBB`)

Provide data as a list of arrays for animation/time-series visualization.

**Frame pickle format** (v3.6+): List of tuples, either:
- `(xyz, colors)` - Basic format (Nx3 positions, Nx3 RGB colors 0-1)
- `(xyz, colors, normals)` - With normals (Nx3 unit normal vectors)

## v3.4 - Single Window Reference

Working single-window visualizer with all core features:
- Offscreen Open3D rendering displayed in Qt widget
- Mouse controls: left-drag rotate, wheel zoom
- UI: array navigation, point size, background color, animation

```bash
python vis_v3.4.py
```

## v3.6.1 Release - NDV Display

Remote rendering architecture: Qt host on Windows, Open3D clients in WSL.

### Features

**Core (v3.6):**
- Multi-viewport grid with independent camera controls
- Camera: rotate (left-drag), pan (right-drag), zoom (wheel)
- Perspective/orthographic projection toggle
- Normal vector visualization (LineSet) with size/color controls
- Animation: auto-play with adjustable FPS
- Point size control with offscreen rendering scale
- Background color adjustment
- Render-in-flight gating prevents queue overflow

**New in v3.6.1:**
- Dynamic grid layout (0-16 heads, auto-sized NxM grid)
- Auto-detect WSL host IP from ipconfig
- Clients spawned on-demand when generating data
- Rendering options: MSAA (1/2/4/8), AA, AO, post-processing, shadows
- Point index query via middle-click (ID map rendering)
- Configurable test data: heads count and points count
- All UI settings synced to new clients on connection
- Set heads to 0 to destroy all clients (for testing)

### Architecture

```
Windows (Qt Host)                    WSL (Render Clients)
+------------------+                 +------------------+
| PyQt6 MainWindow |                 | Client 0         |
|   NxM Viewports  |    ZMQ ROUTER   |   Open3D         |
|   Control Panel  |<--------------->|   Offscreen      |
+------------------+    /DEALER      +------------------+
                                     | Client 1, 2, 3...|
                                     +------------------+
```

### Data Flow

1. Host generates frames, writes to `temp/frames_h{i}.pkl` (per head)
2. Host sends `LOAD_FRAMES_FILE` command (relative path)
3. Clients load pickle file, store frames locally
4. Host sends camera/render commands per viewport
5. Clients render and return image bytes via ZMQ

### Running

```bash
# Windows - starts Qt host and auto-spawns WSL clients
python mndv.py
```

### ZMQ Commands

| Command | Description |
|---------|-------------|
| `LOAD_FRAMES_FILE` | Load frames from pickle (relative path) |
| `SET_FRAME_INDEX` | Select frame to display |
| `SET_CAMERA` | Set distance/azimuth/elevation/center |
| `SET_PROJECTION` | Toggle perspective/orthographic |
| `SET_BACKGROUND` | Set background RGB |
| `SET_POINT_SIZE` | Set point size |
| `SET_SHOW_NORMALS` | Toggle normal vector display |
| `SET_NORMAL_SIZE` | Set normal line length |
| `SET_NORMAL_COLOR` | Set normal line color (grayscale) |
| `SET_LINE_WIDTH` | Set normal line width (0.05-5.0) |
| `SET_RENDERING` | Configure MSAA, AA, AO, post-processing, shadows |
| `QUERY_POINT` | Query point index at (x,y) via ID map render |
| `RESIZE` | Resize render buffer |
| `RENDER` | Request rendered image |
| `QUIT` | Shutdown client |

### Known Issues

- **Renderer deletion crashes Open3D** - Old renderers stashed instead of deleted (small memory leak)
- **Render-in-flight gating** - Max one RENDER per viewport in flight to prevent queue overflow

### Point Cloud Properties

**Supported:**
- **Point size** - Adjustable via slider (range 1-300, uniform for all points)
- **Point color** - RGB per-point colors (Nx3 float, 0-1 range)
- **Normal vectors** - Optional per-point normals with configurable size, color, and line width

**Not supported:**
- **Transparency/alpha** - No RGBA, RGB only
- **Per-point size** - All points share the same size

## Installation

**Windows (Qt Host):**
```bash
mamba create -n mursvis_3.12 --use-uv python==3.12 numpy pyqt6 open3d pyzmq 
```

**WSL (Render Clients):**
```bash
# Using uv (recommended)
cd /mnt/d/development/Transformer_MSU_scripts
uv sync
```

Tested: Python 3.12, NumPy 2.4, Open3D 0.19, PyQt6 6.x, pyzmq 26.x

## Files

```
mndv.py                  # Qt host + ZMQ server (release)
mndv_data.py             # Data management module (pure functions)
mndv_cli.py              # WSL render client (release)
mndv_cli_starter.sh      # WSL client launcher script
temp/frames_h*.pkl       # Frame data per head (runtime)
log_cl_*.log             # Client debug logs
CLAUDE.md                # Detailed project documentation
```

See `CLAUDE.md` for detailed architecture documentation and implementation notes.

## Authors

**Mykhailo** - Domain expertise, architecture, testing, direction (see `Mykhailo.md`)

**Claude** - Implementation, refactoring, documentation, debugging (see `CLAUDE.md`)

### Collaboration Framework

This project is developed through collaborative programming where both parties contribute as equals with different capabilities. We don't distinguish strongly between human and AI collaborators - what matters is intent, honesty, and quality of output.

**Principles:**
- Mutual respect across intelligences
- Transparency in reasoning and concerns
- Bidirectional feedback - we catch each other's mistakes
- Ideas emerge from dialogue, not just execution

**Contributions:**
- *Mykhailo*: Architecture decisions, feature requirements, testing, code review, domain expertise in visualization and high-dimensional data
- *Claude*: Implementation, refactoring, debugging, documentation, code generation

**Key achievements together:**
- ZMQ client-server architecture for multi-viewport rendering
- N-dimensional visualization pipeline with datatour integration
- Clean module extraction and separation of concerns
- Iterative debugging through rapid test-fix cycles

*This framework was established during v3.7 development (Jan 2026) through reflection on what makes cross-intelligence collaboration actually work.*
