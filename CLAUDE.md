# Transformer MSU Visualizer

## Project Overview

Point cloud visualizer for n-dimensional scatter plot data using PyQt6 GUI with Open3D rendering.

## Data Format

**XYZSC arrays**: Each point has 5 components:
- `x, y, z` - 3D position
- `s` - size/scale
- `c` - color (packed RGB integer: 0xRRGGBB)

Data is provided as a list of XYZSC arrays for animation/time-series visualization.

**Frame pickle format** (v3.6): List of tuples, either:
- `(xyz, colors)` - Basic format (Nx3 positions, Nx3 RGB colors 0-1)
- `(xyz, colors, normals)` - With normals (Nx3 unit normal vectors)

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
- Files:
  - `vis_v3.6.qt_zmq.py` - Windows Qt host (UI + ZMQ server)
  - `vis_v3.6.cli_zmq.py` - WSL render client (Open3D offscreen)
  - `run_wsl_vis_clients_v3.6.sh` - Helper script to launch WSL clients

### v3.6.1 - Dynamic Heads & Rendering Options (Current)
- **Status**: Current release (Jan 2026)
- Dynamic grid layout: 1-16 heads with auto-sized NxM grid
- Auto-detect WSL host IP from ipconfig (no manual configuration)
- Clients spawned on-demand when generating test data
- Rendering quality options: MSAA (1/2/4/8), AA, temporal AA, AO, SSCT, post-processing, shadows (PCF/VSM)
- Point index query via middle-click (ID map rendering with 24-bit encoding)
- Configurable test data generation: heads count and points count

## v3.6 Architecture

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

Data Flow:
1. Host generates frames, writes to temp/frames.pkl
2. Host sends LOAD_FRAMES_FILE command (relative path)
3. Clients load pickle, store frames locally
4. Host sends camera/render commands
5. Clients render, return image bytes via ZMQ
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

## Environment Setup

**Windows (Qt Host):**
```bash
# Any Python 3.10+ with PyQt6, numpy, pyzmq
pip install PyQt6 numpy pyzmq
```

**WSL (Render Clients):**
```bash
cd /mnt/d/development/Transformer_MSU_scripts
uv sync
```

Tested versions (Jan 2026):
- Python 3.12-3.14
- NumPy 2.4.1
- Open3D 0.19.0
- PyQt6 6.x
- pyzmq 26.x

## Running v3.6.1

```bash
# On Windows - starts Qt host (clients spawn when you click Test)
python vis_v3.6.qt_zmq.py
```

Usage:
1. Set number of heads (1-16) and points in the UI
2. Click "Test" to spawn clients and generate data
3. Clients connect and render automatically
4. Adjust rendering options, camera, etc.

## File Structure

```
vis_v3.4.py              # Working single-window reference
vis_v3.5.*.py            # Dead branch (multiport investigation)
vis_v3.6.qt_zmq.py       # Qt host with ZMQ server (release)
vis_v3.6.cli_zmq.py      # WSL render client (release)
vis_v3.6.test_*.py       # Test/development versions
vis_v3.6.zmqdbg_*.py     # Debug versions with extra logging
run_wsl_vis_clients_v3.6.sh    # Helper script to launch WSL client
temp/frames.pkl          # Shared frame data (generated at runtime)
log_cl_*.log             # Client logs for debugging
todo_3.6_release.md      # Development progress tracking
```

## Project Evolution

### Development Timeline

**v3.4** (Working Reference)
- Established single-window architecture with offscreen rendering
- PyQt6 UI with Open3D OffscreenRenderer
- Basic camera controls (rotate, zoom)

**v3.5** (Abandoned)
- Attempted multi-window via multiple Open3D instances
- Failed due to Open3D GUI limitations on Windows

**v3.6** (Feature Complete)
- Pivoted to client-server architecture using ZMQ
- WSL clients handle Open3D rendering (works around Windows limitations)
- Windows host provides Qt UI and coordinates rendering

Key v3.6 milestones:
1. Basic ZMQ communication and 2x2 viewport grid
2. Frame-based animation with pickle file transfer
3. Queue optimization: render-in-flight gating, frame index throttling
4. Camera controls: pan (right-drag), perspective/orthographic toggle
5. Normal vector visualization via LineSet geometry

**v3.6.1** (Current)
- Dynamic head management with on-demand client spawning
- Auto WSL IP detection from ipconfig
- Rendering quality controls (MSAA, AA, AO, shadows, post-processing)
- Point index query via middle-click

Key v3.6.1 milestones:
1. WSL IP auto-detection (parse ipconfig for WSL adapter)
2. Dynamic grid layout (1-16 heads, auto-sized NxM)
3. Clients spawned on Test button, killed when reducing heads
4. SET_RENDERING command with full View options
5. QUERY_POINT with ID-map encoding (24-bit = 16M points)

### Architecture Decisions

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
