# v3.6 Release Todo List

## File Setup
- [x] Copy vis_v3.6.test_qt_zmq.py → vis_v3.6.qt_zmq.py
- [x] Copy vis_v3.6.test_cli_zmq.py → vis_v3.6.cli_zmq.py
- [x] Copy run_wsl_vis_clients_v3.6.test.sh → run_wsl_vis_clients_v3.6.sh
- [x] Update references in copied files
- [x] Verify basic functionality works

## UI Controls (Host-side only)
- [x] Fix point size slider range (1-300, default 20)
- [x] Add point size label showing current multiplier
- [x] Add auto-play checkbox with QTimer
- [x] Add FPS/speed slider (1-30 FPS)
- [x] Add FPS label showing current value
- [x] Add reset view button
- [x] Add exit button

## Camera Controls (Host + Client)
- [x] Add pan control (right-drag) - Host UI
- [x] Add SET_CAMERA_CENTER ZMQ command - Client (via SET_CAMERA 'center' param)
- [x] Add perspective toggle checkbox - Host
- [x] Add SET_PROJECTION ZMQ command - Client
- [x] Fix aspect ratio on resize - Client (_camera_dirty after resize) 

## Normal Vectors (Host + Client)
- [x] Add normals checkbox - Host
- [x] Add normal size slider (0.001x-2.0x) - Host
- [x] Add normal color slider (grayscale) - Host
- [x] Add LineSet support - Client
- [x] Add SET_SHOW_NORMALS ZMQ command - Client
- [x] Add SET_NORMAL_SIZE ZMQ command - Client
- [x] Add SET_NORMAL_COLOR ZMQ command - Client

## Testing & Polish - 1 - release 3.6 
- [x] Full integration test all features
- [x] Update CLAUDE.md documentation
- [x] Update readme.md with project status

## Testing & Polish - 2 - will be 3.6.1  patch
- [x] Add antialiasing/rendering options selection (MSAA, AA, AO, PostProc, Shadows)
- [x] Add point-idx-query on click (render ID map, middle-click to query)
- [x] Clarify in readme: size/transparency capabilities with current rendering
- [x] Multi-head data generation with dynamic grid layout
- [x] Full integration test all features
- [x] Update CLAUDE.md documentation
- [x] Update readme.md with project status
- [x] Clean up test files or mark as deprecated
- [x] Get tgt ip for wsl from host ipconfig query, ip for "Ethernet adapter (.*) WSL (.*)" 
- [x] When the new windows are created - all the current settings (render, sizes, bg color, etc) have to be applied
- [x] allow 0 heads to shut down all clients
- [x] rename vis_v3.6.qt_zmq.py -> mndv.py, vis_v3.6.cli_zmq.py -> mndv_cli.py, run_wsl_vis_clients_v3.6.sh -> mndv_cli_starter.sh
- [ ] review overall code structure for further modularization and cleanup
---

## Progress Notes

### 2026-01-19: Initial Setup
- Created release versions from test files
- Updated script references and version strings
- Ready for verification and feature implementation

### 2026-01-19: UI Controls Complete
- Fixed point size slider range (1-300, default 20)
- **Point size scale fix**: Divided by 15 for offscreen rendering (`actual_size = value / 15.0`)
- Added auto-play checkbox with QTimer
- **Auto-play throttling fix**: Uses `blockSignals()` and same throttled `request_render()` as mouse interactions
- Added FPS slider (1-30) with label
- Added reset view button
- Added exit button

### 2026-01-20: ZMQ Queue optimization
- queue throttling implemented for RENDER, SET_FRAME_INDEX commands
- on client rendering side - apllies state only before actual render
- prevents flooding the client with too many requests (when queue reaches ~200 commands client hangs)

### 2026-01-20: Normal Vectors Implementation
- Host: Added normals UI controls (checkbox, size slider 0.01x-2.0x, color slider grayscale)
- Host: Added handlers `_on_show_normals_changed`, `_on_normal_size_changed`, `_on_normal_color_changed`
- Host: Test data generator now includes radial normals with rotation
- Client: Added `_update_normals_lineset()` method with Open3D LineSet geometry
- Client: Normals are provided in frame data (NOT auto-estimated)
- Client: Frame format extended to (xyz, colors, normals) tuples - backward compatible with (xyz, colors)
- Client: Added command handlers SET_SHOW_NORMALS, SET_NORMAL_SIZE, SET_NORMAL_COLOR
- Client: Normals rebuild on frame change and resize when enabled

### 2026-01-20: Documentation Update
- Updated CLAUDE.md with project evolution, architecture decisions, and current status
- Updated readme.md with v3.6 feature complete status and full command reference
- Frame pickle format documented: (xyz, colors) or (xyz, colors, normals)

### 2026-01-21: Rendering Settings (v3.6.1)
- Host: Added "Rendering" group box with all View options
  - MSAA dropdown (1/Off, 2, 4, 8)
  - Antialiasing checkbox + Temporal AA sub-option
  - Ambient Occlusion checkbox + SSCT sub-option
  - Post Processing checkbox
  - Shadows checkbox + Type dropdown (PCF, VSM)
- Client: Added `_apply_rendering_settings()` via `renderer.scene.view`
- Client: Added SET_RENDERING command handler
- Dependent sub-options enable/disable based on parent checkbox state

### 2026-01-21: Point Index Query (v3.6.1)
- Host: Middle-click on viewport queries point at cursor position
- Host: Scales widget coordinates to render coordinates
- Host: Displays point index in status label
- Client: `_query_point_at(x, y)` renders ID map with index-encoded colors
- Client: ID encoding: RGB where index = R + G*256 + B*65536 (24-bit = 16M points)
- Client: Temporarily disables AA/MSAA/post-processing for accurate pixel lookup
- Client: QUERY_POINT command returns point_index (-1 if background)

### 2026-01-21: WSL IP Auto-Detection & Multi-Head (v3.6.1)
- Host: Added `get_wsl_host_ip()` function to parse ipconfig for WSL adapter IP
- Host: Detects IP on startup, passes to shell script as 4th parameter
- Shell: Updated `run_wsl_vis_clients_v3.6.sh` to accept and pass `--host` parameter
- Client: Already had `--host` argument support (no changes needed)
- Host: Dynamic grid layout - calculates rows/cols from `ceil(sqrt(num_clients))`
- Host: Multi-head test data generation:
  - Generates separate `temp/frames_h{i}.pkl` per head
  - Each head gets distinct hue-shifted color palette
  - Each head has rotated point distribution for visual distinction
  - Sends head-specific LOAD_FRAMES_FILE to each client

### 2026-01-21: New Client Settings Sync (v3.6.1)
- Host: Added `_sync_all_settings_to_client(client_id)` helper method
- Host: Sends all current UI settings (point size, background, projection, normals, line width, rendering) to newly connected clients
- Host: Called after frame load in `_on_response_received()` instead of just `_on_rendering_changed()`
- Ensures visual consistency when spawning additional clients after adjusting settings