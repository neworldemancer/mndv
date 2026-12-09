# Stereo Parallax — load 1-head dataset as a 2-view stereo pair

**Status**: Done (v3.7.14) — verified live in UI 2026-12-09
**Priority**: current

## Goal

Let a **single-head** dataset be displayed as **two viewports** (a cross-eye
stereo pair). Each view applies a depth-dependent horizontal **parallax** shift
in opposite directions; a Display-tab slider drives the parallax scale.

This replaces the earlier per-head data offset idea — the example datasets now
carry identical heads, and the two stereo views are produced purely at **display
time** (client-side post-processing of projected frames; live, no frame regen).

## Settled design (author, 2026-06)

### Parallax model (client-side, in `set_points`)
Per view, shift the projected x by depth:
```
x' = x + eye * scale * (z - z0)
```
- `z` = projected depth (the 3rd frame axis, `xyz[:, 2]`).
- `eye` = −1 for the left view, +1 for the right view.
- `scale` ∈ [−0.1, +0.1] from the slider.
- `z0` = convergence depth, **fixed at 0** for now (parameterized in code so it
  can be exposed as a control later).
- y and z unchanged. Field arrows shift with their base point (endpoints are
  computed from the shifted xyz), so arrows stay attached.

### Trigger / scope
- Stereo is offered **only for 1-head datasets**, via a checkbox in the
  **`DatasetDialog`** ("Select Frame Configuration" — the window that asks which
  frame config to load / generate). Checkbox disabled (greyed) when the dataset
  has >1 head.
- When enabled → spawn **2 render clients/viewports both bound to data-head 0**,
  eyes −1 / +1.
- The **parallax slider lives on the Display tab**, enabled only while in stereo
  mode (otherwise hidden/disabled).

## Implementation

### Host (`mndv.py`)
- **Display-vs-data head mapping.** Add `self.head_source: list[int]` (data head
  each client renders) and `self.head_eye: list[int]` (−1/0/+1). Normal mode:
  `head_source = list(range(num_heads))`, `head_eye = [0]*num_heads`. Stereo:
  `head_source = [0, 0]`, `head_eye = [-1, +1]`, 2 display heads.
- `DatasetDialog`: add `Load as stereo (1→2 heads)` checkbox; enable only when
  the dataset is 1-head (pass `n_heads` in, or read from `frames_info`).
  Extend `get_result()` to return the stereo flag.
- `_load_dataset`: read stereo flag; set `head_source`/`head_eye`; call
  `_rebuild_clients(len(head_source))`; after clients connect, send each its
  `SET_PARALLAX_EYE {eye}`.
- `_load_frames`: loop over display clients, use
  `get_frame_filepath(..., self.head_source[i], norm)` (both stereo clients get
  head-0 frames).
- Per-head masks: `_send_point_mask` / `_compute_point_mask` should use
  `head_source[client]` so both stereo clients get head-0's mask.
- Display tab: add parallax `SliderWidget` (range −0.1..+0.1, default 0),
  `_on_parallax_changed` → broadcast `SET_PARALLAX {scale}`. Show/enable only in
  stereo mode. Sync current scale + per-client eye in
  `_sync_all_settings_to_client()`.

### Client (`mndv_cli.py`)
- State: `self.parallax_scale = 0.0`, `self.parallax_eye = 0`, `self.parallax_z0 = 0.0`.
- `set_points`: after final xyz (post point-modifier, post-mask), if
  `parallax_eye != 0 and parallax_scale != 0`:
  `xyz[:, 0] += parallax_eye * parallax_scale * (xyz[:, 2] - parallax_z0)`
  (compute before field endpoints so arrows shift with bases).
- Handlers: `SET_PARALLAX {scale}` and `SET_PARALLAX_EYE {eye}`; both mark frame
  dirty / re-render.

### Docs
- `docs/zmq_protocol.md`: `SET_PARALLAX`, `SET_PARALLAX_EYE`.
- `CHANGELOG.md`: new version entry.

## Steps
- [x] Client: parallax state + `set_points` shift + `SET_PARALLAX` / `SET_PARALLAX_EYE` handlers
- [x] Host: `head_source`/`head_eye` mapping (+ `_data_head`); `_load_norm_frames`, `_send_point_mask`, sync use it
- [x] Host: `DatasetDialog` stereo checkbox (1-head only) + `get_result` flag
- [x] Host: `_load_dataset` stereo branch + eyes via `_sync_all_settings_to_client`
- [x] Host: Display-tab parallax slider + broadcast + sync + enable-only-in-stereo
- [x] Math verified offline: eye=±1 give `x±scale·z`; disparity `2·scale·z`; z=z0 fixed; slider range −0.1..+0.1
- [x] Live UI: load a 1-head example as stereo; slider moves the two clouds oppositely; near/far diverge; arrows stay attached
- [x] Docs: zmq_protocol, CHANGELOG

### Verified offline
- All four files compile; parallax shift + slider mapping unit-checked.
- Reload without client rebuild still re-syncs eyes/scale/mask (sync runs on every `LOAD_FRAMES_FILE` ack).

## Open / later
- Expose `z0` (convergence) as a second control if needed.
- Anaglyph/overlay mode (currently two separate viewports only).


### Review
- Verified by author in the live UI (2026-12-09): 1-head dataset loads as 2 views, depth parallax controlled by the slider.
