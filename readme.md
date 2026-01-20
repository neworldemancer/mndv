# Transformer MSU Visualizer

Point cloud visualizer for n-dimensional scatter plot data using PyQt6 GUI with Open3D rendering.

## Versions

| Version | Status | Description |
|---------|--------|-------------|
| v3.4 | **Working reference** | Single window, single Open3D instance |
| v3.5 | Dead branch | Multiport investigation (abandoned) |
| v3.6 | **Active** | Multi-viewport via ZMQ + WSL remote rendering |

## Data Format

**XYZSC arrays**: each point has 5 components:
- `x, y, z` - 3D position
- `s` - size
- `c` - color (packed RGB integer: `0xRRGGBB`)

Provide data as a list of arrays for animation/time-series visualization.

## v3.4 - Single Window Reference

Working single-window visualizer with all core features:
- Offscreen Open3D rendering displayed in Qt widget
- Mouse controls: left-drag rotate, wheel zoom
- UI: array navigation, point size, background color, animation

```bash
python vis_v3.4.py
```

## v3.6 - Multi-Viewport with ZMQ

Remote rendering architecture: Qt host on Windows, Open3D clients in WSL.

### Architecture

```
Windows (Qt Host)                    WSL (Render Clients)
+------------------+                 +------------------+
| PyQt6 MainWindow |                 | Client 0         |
|   2x2 Viewports  |    ZMQ ROUTER   |   Open3D         |
|   Control Panel  |<--------------->|   Offscreen      |
+------------------+    /DEALER      +------------------+
                                     | Client 1, 2, 3...|
                                     +------------------+
```

### Data Flow

1. Host generates frames, writes to `temp/frames.pkl`
2. Host sends `LOAD_FRAMES_FILE` command (relative path)
3. Clients load pickle file, store frames locally
4. Host sends camera/render commands per viewport
5. Clients render and return image bytes via ZMQ

### Running

```bash
# Windows - starts Qt host and auto-spawns WSL clients
python vis_v3.6.test_qt_zmq.py
```

### ZMQ Commands

| Command | Description |
|---------|-------------|
| `LOAD_FRAMES_FILE` | Load frames from pickle (relative path) |
| `SET_FRAME_INDEX` | Select frame to display |
| `SET_CAMERA` | Set distance/azimuth/elevation |
| `SET_BACKGROUND` | Set background RGB |
| `SET_POINT_SIZE` | Set point size |
| `RESIZE` | Resize render buffer |
| `RENDER` | Request rendered image |
| `QUIT` | Shutdown client |

### Known Issues

- **Renderer deletion crashes Open3D** - Old renderers stashed instead of deleted (small memory leak)
- **Render throttling** - Max 50ms between renders during mouse interaction

## Installation

**Windows (Qt Host):**
```bash
pip install PyQt6 numpy pyzmq
```

**WSL (Render Clients):**
```bash
# Using uv (recommended)
cd /mnt/d/development/Transformer_MSU_scripts
uv sync
```

Tested: Python 3.12+, NumPy 2.4, Open3D 0.19, PyQt6 6.x, pyzmq 26.x

## Files

```
vis_v3.4.py              # Single-window reference (working)
vis_v3.5.*.py            # Multiport investigation (dead branch)
vis_v3.6.test_qt_zmq.py  # Qt host + ZMQ server
vis_v3.6.test_cli_zmq.py # WSL render client
run_wsl_vis_clients_v3.6.test.sh    # WSL client launcher script
temp/frames.pkl          # Shared frame data (runtime)
log_cl_*.log             # Client debug logs
```

## ToDo next steps:
Awesome!

Now we pretify towards release v3.6. 
1. copy vis3.6.test* into non-test version, including the shell script. 
2. list features that are present in 3.4 but not in this 3.6.qt/cli_zmq
(copied from 3.6.test*). I know that some features are missing but i can miss some myself: 
propoer point size range, vectors ("normals"), vector color/size selector, perspective, autoplay &
framerate setting, etc. key fucntionality should be same as in 3.4 but applied to the new multi-ports
setting working via zmq with off-screen rendering. the list should be designed as todo_3.6_release.md, 
so that finished and tested items can be checkboxed out once completed and progress/difficulties can be tracked. 
order the items in the optimal implementation&testing order.
3. proceed to implementing one by one for step by step testing.