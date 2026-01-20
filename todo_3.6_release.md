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
- [ ] Add normals checkbox - Host
- [ ] Add normal size slider (0.001x-2.0x) - Host
- [ ] Add normal color slider (grayscale) - Host
- [ ] Add LineSet support - Client
- [ ] Add SET_SHOW_NORMALS ZMQ command - Client
- [ ] Add SET_NORMAL_SIZE ZMQ command - Client
- [ ] Add SET_NORMAL_COLOR ZMQ command - Client

## Testing & Polish
- [ ] Full integration test all features
- [ ] Update CLAUDE.md documentation
- [ ] Clean up test files or mark as deprecated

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