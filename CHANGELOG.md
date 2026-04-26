# Changelog

All notable changes to NDV Display (Native-Dimensional Visualizer) are documented in this file.

## Releases

| Version | Date       | Highlights |
|---------|------------|------------|
| v3.7.7  | 2026-04-26 | UX polish: slider double-click reset, log-mapped Field Scale, status bar with head hover, viewport maximize/restore on dbl-click |
| v3.7.6  | 2026-04-26 | Charge percentile range filter (per head, log-tail, signed q or \|q\|); `swap` point modifier |
| v3.7.5  | 2026-04-26 | Field selector with link-layers / link-sequence modifiers; client field-dict groundwork |
| v3.7.4  | 2026-04-09 | Point offset mode (`sub_layer0`), synthetic test dataset |
| v3.7.3  | 2026-02-23 | ZMQ thread-safety, client ID fix, first-render fix |
| v3.7.2  | 2026-02-14 | Code modularization, common zoom, bug fixes |
| v3.7.1  | 2026-02-11 | Structured datasets, display clients, improved UX |
| v3.7    | 2026-02-02 | N-dimensional visualization via datatour |
| v3.6.1  | 2026-01-21 | Dynamic heads, auto WSL IP, rendering options |
| v3.6.0  | 2026-01-20 | ZMQ client-server architecture |

---

## [v3.7.7] - 2026-04-26

### Added
- **Slider double-click reset** — every `SliderWidget` now resets to its
  `slider_default` on double-click of the slider track/handle. Backed by a tiny
  `DoubleClickResetSlider` subclass so the behavior is uniform across all sliders
  with no per-call wiring.
- **Log-mapped Field Scale** — `FIELD_SCALE_SLIDER` switched to a log10 mapping
  symmetric around `1.00x`. New range ≈ `3.16e-4x … 63x` (~5.3 decades; ±~3.5/+1.8
  dex from neutral), default `1.00x`. `SliderConfig.log_scale` flag drives a
  `display = 10**(slider_value / divisor)` mapping inside `SliderWidget`.
- **Status bar** — main window now exposes `statusBar()`. Default message reflects
  startup state.
- **Head hover identification** — moving the cursor over a viewport shows
  `Head N / total  (head_renderer-NNNN)` in the status bar; leaving restores the
  default. `ViewportWidget.hover_entered` / `hover_left` signals are wired in
  `_rebuild_viewport_grid`.
- **Viewport maximize/restore on double-click** — left double-click on any head's
  viewport expands it to span the entire grid (siblings hidden, widget raised);
  a second double-click on the same viewport restores the original grid position
  and re-shows siblings. Original `(row, col, rspan, cspan)` is captured before
  maximizing via `QGridLayout.getItemPosition`. Camera state and aspect ratio are
  untouched — only the widget's grid cell changes. Resets automatically when the
  viewport grid is rebuilt (e.g. head count change).

---

## [v3.7.6] - 2026-04-26

### Added
- **Charge percentile range filter** — new "Charge percentile (per head)" group at the
  top of the Filter tab. Two sliders (`From`/`To`) select a quantile range over each
  head's charge distribution; points outside the range are masked out. Composes (AND)
  with the existing label filter.
  - **Per-head independence** — quantile bounds are computed from each head's own
    distribution, so the cut is invariant to absolute charge magnitudes.
  - **Log-tail axis** — slider position `s ∈ [-80, +80]` maps to quantile `q` on a
    smooth log-tail axis: at `s = -80` → `10⁻⁸`, at `s = 0` → `0.5`, at `s = +80`
    → `1 − 10⁻⁸`. `log10(q)` interpolates linearly from `log10(0.5)` to `-8` on the
    low half and `log10(1−q)` does the same on the high half — so resolution is
    fine in the tails and smooth through the median (no seam jump at `s = 0`).
  - **`|q|` toggle** — "Range over |q|" checkbox switches the percentile reference
    from signed `q` to magnitude `|q|`, so the range selects on absolute value tails
    (useful when sign is symmetric and the interesting cut is on magnitude).
  - **Handle swap** — dragging the lower handle past the upper one (or vice versa)
    swaps their values: the dragged value becomes the new opposite bound. No clamping,
    no dead zones.
  - **Per-head SET_POINT_MASK** — mask pipeline refactored from broadcast to per-head
    `send_command(head_idx, …)`; `_compute_point_mask(head_idx)` ANDs the global label
    mask with the per-head charge mask. `_sync_all_settings_to_client` now sends the
    per-head mask so late joiners get the right cut.
  - **Reset wiring** — group-local "Reset" button restores `[0, 100]%`; `Show All` and
    dataset load both reset percentile (and `|q|` mode) along with label filters.

### Changed
- Refactored `_compute_point_mask` into `_compute_label_visible_mask` (global) and
  `_compute_charge_visible_mask(head_idx)` (per head) for separation of concerns.

### Added (point modifier)
- **`swap` point modifier** — new option in the Modifier selector. Renders the stored
  `'force'` field as point positions and the original positions as the arrows (literal
  coords ↔ field swap), useful for "where does the force point to" visual inspection.
  Bypasses the Field selector in this mode — the original xyz is the active arrows.

---

## [v3.7.5] - 2026-04-26

### Changed
- **Renamed** `SET_POINT_OFFSET` → `SET_POINT_MODIFIER` (and `point_offset_mode` →
  `point_modifier_mode`, UI label "Offset:" → "Modifier:") — symmetric with the new
  `SET_FIELD_MODIFIER`. Mode values unchanged (`'none'`, `'sub_layer0'`).

### Added
- **Field selector** — new "Field:" dropdown in the Vector Field panel choosing which
  named vector field is rendered. Options:
  - `force` — the stored model output field (default)
  - `link_layers` — computed at render time as `R[l+1] − R[l]` per point (displacement
    to the layer-(l+1) counterpart). Makes layer-to-layer movement of representations
    directly visible. Last layer maps to itself (zero vector).
  - `link_sequence` — computed at render time as `R[s+1] − R[s]` per point (displacement
    to the seq-position-(s+1) counterpart, within the same layer & sample). Makes
    sequence-axis structure directly visible. Last seq position maps to itself (zero).
  - Client builds `_next_layer_map` (from `layer_idx`) and `_next_seq_map` (from
    `seq_pos`) index arrays on frame load, using the same per-key mask convention as
    `_layer0_map` (no axis-order assumption).
  - Computed at render time from raw positions; orthogonal to point offset
    (`sub_layer0` composes correctly with link fields — displacement vectors are
    invariant under the layer-0 subtraction).
  - Use the existing "Show Field" checkbox to toggle visibility — selector picks WHICH field.
  - New ZMQ command `SET_FIELD_MODIFIER {mode}` (mode = field key) synced to all clients
    including late joiners.
- **Client-side named-field dict** — `set_points()` now accepts `field` as either an
  `Nx3` ndarray (auto-wrapped as `{'force': arr}`) or a `dict[str, ndarray]`. Internal
  selection by modifier mode; falls back to first available field if requested key is
  missing. Forward-compatible: a future ds-generation iteration can route named field
  dicts through the pipeline (and the dropdown can be populated from dict keys) without
  client refactor.

---

## [v3.7.4] - 2026-04-09

### Added
- **Point offset mode** — new "Offset:" dropdown in the Point Cloud panel (`none` / `sub_layer0`).
  When `sub_layer0` is active, each point's layer-0 counterpart position is subtracted at render
  time, centering the view on per-token drift from the first transformer layer rather than
  absolute embedding positions.
  - Client builds a `_layer0_map` index array on frame load by reading `layer_idx` from
    `nd.pkl`; mapping is label-driven (per-layer mask, no axis-order assumption).
  - Offset applied on full point array before point-mask subsetting.
  - New ZMQ command `SET_POINT_OFFSET {mode}` synced to all clients including late joiners.
- **Synthetic test dataset** — `generate_datasets.py --generate-test-vectors` creates
  `datasets/test_vectors/`: unit-sphere points across L layers with sequential-connection
  field vectors (known length) and a per-layer shift for validating `sub_layer0`.

---

## [v3.7.3] - 2026-02-23

### Fixed
- **ZMQ thread-safety** — all socket operations go through a `queue.Queue`; `send_command`/`send_to_all` only enqueue, `_drain_outgoing` does all sends in the ZMQ thread
- **ZMQ client ID management** — added `_id_to_identity` reverse dict (O(1) lookup); fixed `image_received`/`response_received` signal types to `pyqtSignal(object, ...)`; added explicit `isinstance(client_id, int)` guards in host handlers; display client now sends full `"display-image"` identity as `client_id`
- **Client count denominator** — correctly includes display processes everywhere
- **First-render correctness** — removed premature `_render_all()` from `_load_norm_frames()`; render triggered only after settings sync

### Changed
- **UI defaults** — orthographic projection on by default; sync-scale on by default
- **Machine-local conda path override** — `m.bat`/`m.sh` check for `user_conda_path.bat`/`user_conda_path.sh`

---

## (v3.7.2)

### Added
- Optional common zoom: sync zoom level across all viewports

### Changed
- Extracted shared modules from monolithic files:
  - `mndv_constants.py` — centralized constants and slider configs (replaced scattered magic numbers)
  - `mndv_utils.py` — `ThrottledSender` and `AutoFPSController` utilities
  - `mndv_widgets.py` — reusable `SliderWidget` and `GenericSliderHandler` (simplified repetitive UI)
  - `mndv_cli_utils.py` — `Frame`, `FrameManager`, `DirtyFlagsManager`, `CommandDispatcher` (client-side)
- Unified delayed call patterns (throttled render, auto-FPS) into shared utilities
- Improved logging with UTF-8 encoding

### Fixed
- Display clients spawned before ZMQ server port confirmed — caused connection failures when default port was in use and auto-incremented
- Display client quit bug

---

## (v3.7.1) - 2026-02-11

### Added
- Structured dataset storage with nd.pkl, samples.pkl, frames_info.pkl
- Sample display interface and image display client for point inspection
- Auto-FPS mode for smoother animation rendering
- Multi-instance easy starting

### Changed
- Unified client interfaces (renamed rendering clients to head_renderer)
- Improved logging with traceback support
- Unified sample datasets generation

### Fixed
- Bug fix for data crash when no vectors present

---

## [v3.7] - 2026-02-02

N-dimensional point cloud visualization via datatour projections.

### Added
- Load external Nd scalar + vector pointcloud data
- GrandTour projection approach via datatour library
- Color modes: point_id, random, z_depth, label-based, one-vs-rest
- Normalization modes: center, cube
- Data import interface for third-party data
- Server IP identification without WSL (Mac/Linux support)
- Collaborative guidelines formalized (Mykhailo.md)

### Changed
- Refactored normals to vector field system
- Different line width scaling for orthographic projection (10x wider)
- Replaced prints with logging throughout
- Increased waiting time for clients
- Enforced LF line endings via .gitattributes

### Fixed
- Projection regeneration upon color mode change
- Avoided frame regeneration for same loaded data

### Removed
- Old/test versions cleaned up
- Non-essential normalization modes eliminated

---

## [v3.6.1] - 2026-01-21

Dynamic grid layout and improved UX.

### Added
- Dynamic heads: 0-16 viewports with auto-sized NxM grid
- Auto-detect WSL host IP from ipconfig
- Line width slider (0.05-5.0) for normal vectors
- Point label display for mid-click query results
- Points count spinbox
- Auto-render after client loads frames
- Support for running locally without WSL on Linux/Mac

### Changed
- Replaced spinboxes with text inputs for heads/points
- Renamed "Generate" button to "Test"
- Tidied up UI with render options

### Fixed
- Background color on point ID rendering
- Removed killed clients from ZMQ tracking
- Fixed render defaults
- Send resize and default render options before first render

---

## [v3.6.0] - 2026-01-20

ZMQ-based client-server architecture with multi-viewport rendering.

### Added
- ZMQ ROUTER/DEALER communication between Windows host and WSL clients
- Off-screen rendering clients running in WSL
- Multi-window multi-data visualization (2x2 viewport grid)
- Camera controls: left-drag rotate, wheel zoom
- Render throttling to prevent queue overflow

### Changed
- Decoupled UI (Windows/Qt) from rendering (WSL/Open3D)
- ZMQ queue optimization for render performance

---

## Pre-v3.6 History

### v3.5 - Dead Branch
- Attempted multi-window via multiple Open3D instances
- Abandoned due to Open3D limitations

### v3.4 - Working Dev Reference
- Single Open3D window with PyQt6 controls
- Offscreen rendering captured to Qt widget
- Mouse controls for camera manipulation

### v3.3 and earlier
- Initial visualization implementations
- Performance and stability improvements
- Basic docstrings and readme

### Initial Commit
- Transformer MSU visualization scripts
