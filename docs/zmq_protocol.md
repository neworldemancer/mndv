# ZMQ Protocol Reference

## Naming Convention

- **Commands** (host → client): UPPERCASE
- **Responses** (client → host): lowercase

## Commands: Host → Render Clients (`head_renderer-*`)

| Command | Parameters | Description |
|---------|------------|-------------|
| `LOAD_FRAMES_FILE` | `path` (str, relative to script) | Load frames from pickle file |
| `SET_FRAME_INDEX` | `index` (int) | Select which frame to display |
| `SET_CAMERA` | `distance`, `azimuth`, `elevation`, `center` | Set camera pose (supports pan) |
| `SET_PROJECTION` | `orthographic` (bool) | Toggle perspective/orthographic |
| `SET_BACKGROUND` | `r`, `g`, `b` (float 0-1) | Set background color |
| `SET_POINT_SIZE` | `size` (float) | Set point size (UI value ÷ 15) |
| `SET_COLOR_MODE` | `color_mode` (str) | Switch active color mode |
| `SET_POINT_MASK` | `indices` (hex int32 bytes, or null) | Restrict visible points by index array |
| `SET_POINT_MODIFIER` | `mode` (str: `'none'` \| `'sub_layer0'` \| `'swap'`) | Apply per-point modifier at render time. `'sub_layer0'`: subtract layer-0 position from each point. `'swap'`: render the stored `'force'` field as point positions and the original positions as the arrows (literal coords ↔ field swap; bypasses the field selector — original xyz becomes the rendered arrows) |
| `SET_FIELD_MODIFIER` | `mode` (str: field key, e.g. `'force'` \| `'force_max1'` \| `'link_layers'` \| `'link_sequence'`) | Select active vector field by key. `'force'` = stored model output field; `'force_max1'` = `'force'` divided by the per-head max norm (frame-invariant — the field's 3rd component carries complementary-depth `uvz`, so `\|[u,v,uvz]\|` equals the full Nd norm and survives datatour rotation); `'link_layers'` = `R[l+1] − R[l]` per point (last layer → zero); `'link_sequence'` = `R[s+1] − R[s]` per point (last seq pos → zero). Future: keys driven by named-field dict from ds generation |
| `SET_SHOW_FIELD` | `show` (bool) | Toggle vector field display |
| `SET_FIELD_SCALE` | `size` (float) | Set field vector line length multiplier (UI: log slider, 3.16e-5 .. 631x, default 1x) |
| `SET_FIELD_COLOR` | `color` (float 0-1, grayscale) | Set field vector line color |
| `SET_FIELD_LINE_WIDTH` | `width` (float) | Set field vector line width |
| `SET_PARALLAX` | `scale` (float, ~[-0.1, +0.1]) | Stereo parallax scale (shared by both views). Shifts projected x by depth: `x' = x + eye·scale·(z − z0)`, `z0 = 0`; field arrow tips are shifted by their own rendered depth (`z + f_z·field_scale`). UI default −0.017 in stereo, 0 otherwise |
| `SET_PARALLAX_EYE` | `eye` (int: `-1` \| `+1` \| `0`) | Set this view's stereo eye (left/right/off). Host sends `-1`/`+1` to the two views of a 1-head dataset loaded as stereo; `0` = normal (no parallax) |
| `SET_RENDERING` | `msaa`, `antialiasing`, `aa_temporal`, `ambient_occlusion`, `ao_ssct`, `post_processing`, `shadowing`, `shadow_type` | Configure rendering quality options. The host always sends `post_processing`, `aa_temporal`, `ambient_occlusion`, `ao_ssct`, `shadowing` = false (v3.8.0: PP alters data colours; points are unlit) |
| `QUERY_POINT` | `x`, `y` (int, pixel coords) | Query point index at location via ID map |
| `RESIZE` | `width`, `height` (int) | Resize render buffer |
| `RENDER` | — | Request rendered image |
| `PING` | — | Health check |
| `QUIT` | — | Shutdown client |

## Commands: Host → Display Clients (`display-*`)

| Command | Parameters | Description |
|---------|------------|-------------|
| `LOAD_SAMPLES` | `samples_file`, `data_dir`, `labels` | Point the display(s) at a samples file (`samples.npz` preferred, legacy `samples.pkl` still accepted). The unified `display_client.py` opens the NPZ, reads `sample_display_kind`, and dispatches to the renderer registered in `mndv_constants.KIND_RENDERERS`. The host does not peek the file — kind dispatch lives in the file itself (schema: `external/sample_display.py`). |
| `CLEAR_SAMPLES` | — | Clear loaded samples |
| `POINT_QUERY` | `point_id`, `head` | Show sample at given original point index |
| `QUIT` | — | Shutdown client |

## Responses: Render Client → Host

| Field | Type | Context |
|-------|------|---------|
| `ok` | bool | All commands |
| `image_bytes` | hex str | RENDER response |
| `shape` | [h, w, c] | RENDER response |
| `render_ms` | float | RENDER response |
| `frame_count` | int | LOAD_FRAMES_FILE response |
| `point_index` | int (-1 = background) | QUERY_POINT response |
| `query_x`, `query_y` | int | QUERY_POINT response (echo) |

## Registration Messages: Client → Host

| Type | Fields | Direction |
|------|--------|-----------|
| `REGISTER` | `client_id` (int), `width`, `height` | Render client → host |
| `REGISTER_DISP` | `client_id` (str: `"display-{name}"`) | Display client → host |

## Point Mask Encoding (`SET_POINT_MASK`)

```python
# Host encodes:
indices = np.where(visible_mask)[0].astype(np.int32)
encoded = indices.tobytes().hex()
cmd = {'cmd': 'SET_POINT_MASK', 'indices': encoded}
# or {'indices': None} to show all points

# Client decodes:
indices = np.frombuffer(bytes.fromhex(raw), dtype=np.int32)
```

**Important:** `QUERY_POINT` always returns the **original** point index (index into the full
unmasked dataset), not an index within the masked subset. This is because the ID map is rendered
using the original point indices encoded into RGB values.

## Point Index Encoding (ID Map Render)

```
index = R + G*256 + B*65536   (24-bit, supports up to 16M points)
```

ID map rendering temporarily disables AA/MSAA/post-processing for accurate pixel lookup.

## Limitations

- **No transparency/alpha** — Point clouds use RGB only (RGBA requires C++ shader extension)
- **Uniform point size** — All points share the same size (same reason)

## Known Issues / Workarounds

1. **Open3D OffscreenRenderer deletion crashes** — Old renderers stashed instead of deleted
   (small memory leak, acceptable for infrequent resizes)
2. **Render-in-flight gating** — Max one RENDER per viewport in flight at a time to prevent
   queue overflow; other commands flow freely
3. **Line width too thin in orthographic mode** — Scale line width ~5x for orthographic
   (lines appear much thinner without perspective foreshortening)
