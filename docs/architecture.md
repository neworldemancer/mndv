# MNDV Architecture

## System Diagram

![mNDV architecture](img/architecture.svg)

The same in plain text:

All processes run locally on one machine (Windows, macOS or Linux) and talk over ZMQ on `127.0.0.1`.

```
Qt Host (mndv.py)                    Render heads (mndv_cli.py, 1 process each)
+------------------+                 +------------------+
| PyQt6 MainWindow |                 | head_renderer-0  |
|   +----------+   |    ZMQ ROUTER   |   Open3D         |
|   | Viewport0|<--+-----------------+-->OffscreenRender|
|   +----------+   |    /DEALER      +------------------+
|   | Viewport1|<--+----+            +------------------+
|   +----------+   |    |            | head_renderer-1  |
|   | Viewport2|<--+----+            +------------------+
|   +----------+   |    |            +------------------+
|   | Viewport3|<--+----+            | head_renderer-N  |
|   |ControlPnl|   |    |            +------------------+
+------------------+    |
                        |            Display clients (display_client.py)
                        +----------->| display-<name>   |
                                     |   Sample viewer  |
                                     +------------------+
```

## Code Organization (since v3.7.16)

The three processes each have a thin entry module plus a package of single-concern modules:

| Process | Entry | Package |
|---------|-------|---------|
| Host (Qt UI + ZMQ ROUTER) | `mndv.py` — `MainWindow(ClientsMixin, FiltersMixin, PanelMixin, ControlsMixin, DataMixin, QMainWindow)` | `mndv_host/` |
| Render head (Open3D offscreen) | `mndv_cli.py` — `Open3DRenderClient(CommandsMixin, PickingMixin)` | `mndv_render/` |
| Display client (sample inspection) | `display_client.py` — kind -> renderer dispatch | `mndv_display/` (one renderer per kind) |

Mixins are plain classes with no `__init__`: all state is created in the entry class's `__init__`
and shared via `self`, so moving a method between mixins never changes behaviour. The split was a
pure move (method sources verified identical); only repo-root path lookups were adapted.

## Client Types

- `head_renderer-{id}` — render heads: Open3D offscreen rendering, one process per viewport
- `display-{type}` — display clients for auxiliary features (e.g., sample inspection)

## Data Flow

### Pre-generated datasets (from `datasets/` directory)

1. `generate_datasets.py` creates structured datasets in `datasets/{dsname}/`
2. Host loads `nd.pkl`, shows dialog to select frame configuration
3. Host sends `LOAD_FRAMES_FILE` pointing to `datasets/{dsname}/frames_{id}/h{head}_{norm}.pkl`
4. Render clients load frames, host sends camera/render commands
5. Clients render, return images via ZMQ
6. On middle-click: host queries point index, sends to display clients with sample data

### Custom data (via "Load" button)

1. Host loads `nd.pkl` from selected directory
2. Host generates frames on-demand (or user selects pre-generated) in same directory
3. Same flow as above from step 3

## Architecture Decisions

**Why one process per render head (+ ZMQ)?**
- Heads render in parallel: no GIL contention, and Open3D runs one rendering engine per process
- A renderer crash (Open3D's OffscreenRenderer destructor can segfault) cannot take down the UI
- On Windows, Open3D 0.20 cannot be loaded into a process that already imported PyQt6
- ZMQ provides clean message-passing; the protocol is unchanged from the WSL era (until v3.7.15 Windows heads ran
  in WSL because Open3D < 0.20 had no offscreen renderer on Windows)

**Why render-in-flight gating?**
- Rapid mouse interactions can flood the command queue with RENDER requests
- RENDER is the most expensive command (~30-100ms); even a handful of rapid requests
  causes backpressure
- Single in-flight render per viewport prevents backpressure
- Other commands (SET_CAMERA, SET_FRAME_INDEX) flow freely, updating state for the
  next render without overwhelming the client
- Dataset geometry updates (potentially millions of points) are deferred to just
  before next render for the same reason

## Implementation Notes

**Point size scaling:**
- UI slider range 1-300, divided by 15 for offscreen rendering (`actual_size = value / 15.0`)

**ZMQ queue optimization:**
- Throttling implemented for RENDER, SET_FRAME_INDEX commands
- Client applies state only before actual render
- Prevents flooding (~200 queued commands causes client hang)

**Point index query (ID map):**
- RGB encoding: `index = R + G*256 + B*65536` (24-bit = 16M points max)
- Temporarily disables AA/MSAA/post-processing for accurate pixel lookup
- Returns the original point index (not a subset index) — important when masks are active

**Vector field:**
- Vectors per point provided in frame data: `(xyz, colors, normals)` tuples
- LineSet geometry rebuilt on frame change when enabled
- Line width scaled ~5x in orthographic mode (lines appear thinner without perspective)

**Dataset structure:**
- Pre-generated datasets stored in `datasets/{dsname}/`
- Frame files: `frames_{id}/h{head}_{norm}.pkl` per head/norm combination
- `frames_info.pkl` indexes available n_rot/n_steps configurations
- Custom data: frames are built on demand into `frames_{id}/` inside the loaded dataset directory (`temp/` only holds generate_datasets.py torch scratch files)

**ZMQ port auto-increment:**
- If default port (5555) is in use, automatically tries next port (up to 1000 attempts)
- `port_bound` signal notifies MainWindow of actual port for client spawning
- Display clients spawned in `_on_port_bound` callback to ensure correct port

**Auto FPS animation mode:**
- Checkbox next to Auto Play; when checked, disables FPS slider
- Buffers incoming images, updates all viewports simultaneously when last arrives
- Triggers next frame immediately on completion (maximum throughput)
- Graceful flush of buffered images when toggling off

**ZMQ thread safety (v3.7.3):**
- `ZMQHostThread` public methods (`send_command`, `send_to_all`, `remove_client`, `stop`)
  only enqueue to a `queue.Queue`; no socket access from the main thread
- `_drain_outgoing()` runs at the top of every `run()` loop iteration and performs all sends
- `_client_count: int` (GIL-atomic) replaces cross-thread reads of `clients` dict
- `_id_to_identity` dict provides O(1) reverse lookup (client_id → ZMQ identity bytes)

**First-render correctness (v3.7.3):**
- `_render_all()` removed from `_load_norm_frames()`; render triggered only after settings
  are synced in `_on_response_received` (frame_count response path)
