# Display Types — Role & Load Contract

**Status**: Routing v2 (kind-based) implemented in v3.7.9 (2026-04-27); all kinds have concrete renderers (`sequence_prediction` reuses the time-series panel)
**Priority**: High — clarifies how each renderer consumes a (per-batch) MNDV dataset
**Touches**: `mndv_display/*` (one renderer per kind), `display_client.py` (dispatch), `mndv_constants.KIND_RENDERERS`, `mndv_host/clients.py` (spawn), `docs/data_format.md`

## Purpose

MNDV spawns **two kinds of children** from the host (`mndv.py`):

1. **Render clients** — one per "head" (`head_renderer-NNNN`), defined in
   `mndv_cli.py`. Off-screen Open3D 3D viewport. Must run on a system with
   GL support (WSL/Linux).
2. **Display clients** — **one unified `display_client.py`** that owns N
   kind-specific renderer panels. On `LOAD_SAMPLES` it loads `samples.npz`,
   reads `sample_display_kind` (the namespaced schema in
   `external/sample_display.py`), and swaps a `QStackedWidget` to the
   matching renderer registered in `mndv_constants.KIND_RENDERERS`. Listed
   in `mndv_config.yml :: displays.clients` as `display_client`. Legacy
   single-purpose clients (e.g. `image_display_client.py`) remain as
   templates only.

Both kinds receive their dataset context via ZMQ. Each kind has its **own load
contract** (which files it reads, when, from which directory). Future displays
must follow one of the patterns documented here so the batch-container layout
(see `tasks/completed/completed_20260427_batch_splitting.md` and
`docs/data_format.md` § Batch container) keeps "just working".

---

## 1 — `head_renderer` (`mndv_cli.py`)

### Role
3D viewport for one head. Renders points + (optional) vector fields for the
selected frame. Subscribes to all rendering commands (camera, point size, color
mode, masks, modifiers).

### What it needs
| File | Required | Purpose |
|------|----------|---------|
| `frames_<id>/h<head>_<norm>.pkl` | yes | per-frame point/field arrays |
| `nd.pkl` | yes (for layer/seq maps) | builds `_layer0_map`, `_next_layer_map`, `_next_seq_map` used by point/field modifiers |
| `samples.pkl` | no | not loaded by render client |

### When/how
- Host sends `LOAD_FRAMES_FILE` with a relative `path` to a frame pickle
- Client resolves the frame file, then derives the dataset dir as
  **`file_path.parent.parent`** and reads `nd.pkl` from there
  (`mndv_cli.py:744`)

### Batch-container behavior
- The host MUST send a path *inside* a child `bNNN/` directory (e.g.
  `datasets/<name>/b002/frames_00001/h000_center.pkl`)
- Then `parent.parent` resolves to `datasets/<name>/b002/` — the per-batch
  dataset root — exactly like a flat dataset
- **No code change needed in `mndv_cli.py`** — the host's batch descent
  always sends the child path

### Verification step
- [ ] Load a `bNNN/` dataset; render at least one frame; confirm the layer/seq
      maps were populated (i.e. point/field modifiers behave correctly)

---

## 2 — `image_display` (`image_display_client.py`)

### Role
Displays the original sample image corresponding to the queried point. Reacts
to `POINT_QUERY` messages broadcast when the user clicks a point in any head.

### Trigger key
Spawned when `samples.pkl` contains `'images'` (and optionally
`'images_zoomed'`).

### What it needs
| File | Required | Purpose |
|------|----------|---------|
| `samples.pkl` | yes | per-sample image arrays + metadata |
| `nd.pkl` | yes | provides `labels` (sample idx → meta), `charges` (for hover/highlight overlays in future) |

### When/how
- Host sends a `LOAD_SAMPLES` (or generalized `LOAD_DATASET`) message on
  dataset selection (`mndv.py:2047-2052`) with the dataset directory:
  ```python
  {
      'type': 'LOAD_SAMPLES',
      'data_dir': str(ds_dir),  # child bNNN/ for batch-split datasets
  }
  ```
- Client opens **both** `Path(data_dir) / 'nd.pkl'` and
  `Path(data_dir) / 'samples.pkl'` directly — no need for the host to
  pre-extract `labels` (the current `LOAD_SAMPLES` payload includes a
  JSON-serialized copy of labels; that copy can be dropped once the client
  reads `nd.pkl` itself)
- Subsequent `POINT_QUERY` messages carry the sample index, head id, and any
  per-head context (e.g. clicked seq position)

### Batch-container behavior
- The host MUST set `data_dir = <path to bNNN>` (the child directory), not the
  parent container — so `Path(data_dir) / 'samples.pkl'` resolves to the
  batch's own samples file
- **No code change needed in `image_display_client.py`** for the path; one
  small refactor to read `nd.pkl` directly instead of consuming `labels` from
  the message

### Verification step
- [ ] After loading `bNNN/`, click a point → image updates with that batch's
      sample; switching to `b{N+1}` reloads with the new batch's samples

---

## 3 — `text_display` (`text_display_client.py`) — to be created

### Role
Displays the original text sample (sentence) for the queried point. Two
overlay modes, togglable in the client UI:

| Mode | Visual | Driven by |
|------|--------|-----------|
| **highlight** | one token highlighted | `seq_pos` of the clicked point (token-position label from `nd.pkl`) |
| **charge heatmap** | every token colored by charge magnitude in the **clicked head** | per-head `charges` from `nd.pkl`, sliced to the clicked sample's tokens |

### Trigger key
Spawned when `samples.pkl` contains `'sentences'` (or `'tokens'`).

### What it needs
| File | Required | Purpose |
|------|----------|---------|
| `samples.pkl` | yes | per-sample token lists, e.g. `{'sentences': list[list[str]]}` (one list of tokens per sample, length = max seq) |
| `nd.pkl` | yes | `labels.seq_pos` (token index per point), `labels.sample_idx` (sample per point), `charges` (per-head dict of arrays) |

### When/how
- Same `LOAD_SAMPLES` / `LOAD_DATASET` broadcast as image display; the client
  decides whether it has anything to render based on `samples.pkl` keys (no-op
  if `'sentences'` is missing)
- On `POINT_QUERY`:
  - **highlight mode**: render the sentence for `sample_idx`; bold/colorbox the
    token at `seq_pos` of the clicked point
  - **charge mode**: render the sentence for `sample_idx`; for each token
    position `t`, look up the point with `(sample_idx, seq_pos=t)` in the
    clicked head and color the token by that point's charge (use the same
    `|q|` toggle as the host's percentile filter for consistency)

### Verification step
- [ ] Build a tiny synthetic text dataset with `'sentences'` in `samples.pkl`
- [ ] Click a point → sentence loads with the clicked token highlighted
- [ ] Switch mode → tokens recolored by per-head charge; clicking a different
      head re-paints

---

## 4 — `sequence_display` (`sequence_display_client.py`) — to be created

### Role
Displays per-sample numeric time series (climate-like sequences). Renders **a
small grid of plots — one per channel** (default: 3, e.g. for a 3-variable
climate sample) over the time axis, with a **vertical-line band** marking the
clicked seq position (the token).

### Trigger key
Spawned when `samples.pkl` contains `'series'` (or `'sequences'`) with shape
`(N, T, C)` where `T` = sequence length, `C` = number of channels.

### What it needs
| File | Required | Purpose |
|------|----------|---------|
| `samples.pkl` | yes | per-sample series array `(N, T, C)`; optional `'channel_names'` for plot titles |
| `nd.pkl` | yes | `labels.sample_idx`, `labels.seq_pos` |

### When/how
- Same `LOAD_SAMPLES` / `LOAD_DATASET` broadcast; client no-ops if `'series'`
  missing
- On `POINT_QUERY`:
  - look up `(sample_idx, seq_pos)` for the clicked point
  - draw `C` stacked subplots of `series[sample_idx, :, c]` against `t`
  - overlay a translucent vertical **band** (e.g. `axvspan(seq_pos - 0.5,
    seq_pos + 0.5)`) on each subplot to mark the clicked token
- Channel count `C` is data-driven (3 for the user's climate example; the code
  shouldn't hard-code 3)

### Verification step
- [ ] Build a synthetic climate dataset with `samples['series']` of shape
      `(N, T, 3)`
- [ ] Click a point → 3 stacked plots render, vertical band at the clicked
      seq position
- [ ] Click a different seq position in the same sample → only the band moves
      (no replot needed); click a different sample → all three traces redraw

---

## 5 — `tabular_display` (`tabular_display_client.py`) — to be created

### Role
Displays a single tabular sample (one row of a feature table). Three panes:

1. **Distribution per feature** — small grid of histograms / KDEs over the
   whole dataset, one per feature; a **vertical line** at the clicked sample's
   value marks where this row sits in each distribution
2. **Value table** — feature name → value for the clicked row
3. **Output class** — the label / target for the clicked row (categorical
   shown as text; regression target shown as scalar)

### Trigger key
Spawned when `samples.pkl` contains `'features'` (a 2-D array of shape
`(N, F)`) and ideally `'feature_names'` (length-`F` list of strings).
`'class'` / `'target'` is optional but unlocks the output-class pane.

### What it needs
| File | Required | Purpose |
|------|----------|---------|
| `samples.pkl` | yes | `{'features': (N,F), 'feature_names': [str]*F, 'class': (N,) or None}` |
| `nd.pkl` | yes | `labels.sample_idx` to map a clicked point back to its row |

### When/how
- Same `LOAD_SAMPLES` / `LOAD_DATASET` broadcast; client no-ops if
  `'features'` missing
- On dataset load: precompute per-feature distributions once (histogram bins
  or KDE) — they don't change per click
- On `POINT_QUERY`:
  - look up `sample_idx` for the clicked point
  - in each subplot, redraw / move the vertical line to
    `features[sample_idx, f]` (only the line moves — distribution stays cached)
  - update value-table cells with `features[sample_idx, :]`
  - update output-class label with `class[sample_idx]` (if present)
- Categorical features: render as a bar chart of category counts instead of a
  histogram; the "vline" becomes a highlighted bar

### Verification step
- [ ] Build a synthetic tabular dataset (`features` shape `(N, F)`,
      `feature_names`, `class`)
- [ ] Click a point → all `F` distribution subplots render with a vertical
      line at the row's value; value table + class label match
- [ ] Click a different point → only vlines + table values update; histograms
      do NOT recompute

---

## 6 — Routing: explicit `sample_display_kind` (v3.7.9)

**Decision (2026-04-27, supersedes earlier key-set proposal):** routing is
explicit and lives **inside the file**. Every `samples.npz` carries
`sample_display_kind` per the schema in `external/sample_display.py`. The
unified `display_client.py` reads that field and dispatches to the renderer
registered in `mndv_constants.KIND_RENDERERS`.

| `sample_display_kind` | Renderer class (in `display_client.py`) |
|-----------------------|------------------------------------------|
| `text_classification`    | `TextClassificationRenderer` (concrete) |
| `tabular_classification` | `TabularClassificationRenderer` (concrete) |
| `time_series_regression` | `TimeSeriesRegressionRenderer` (concrete) |
| `sequence_prediction`    | `TimeSeriesRegressionRenderer` (alias — same schema as climate) |
| `generic`                | `GenericRenderer` (concrete fallback) |

**Why kind-in-file (not kind-on-the-wire):** the host stays out of the
schema. The display has to load the file anyway, so it owns the decision.
Adding a kind costs nothing on the host side — only an entry in
`KIND_RENDERERS` plus a renderer class.

### Implementation hooks

1. **Host (`mndv.py :: _load_dataset`)** — broadcast `LOAD_SAMPLES` with
   `samples_file`, `data_dir`, `labels`. No peeking, no `kind`, no
   `available_keys`.
2. **Display (`display_client.py`)** — `_handle_load` opens the NPZ, reads
   `sample_display_kind`, looks up the class via `KIND_RENDERERS`,
   activates the matching panel, and hands the renderer the loaded dict.
3. **Unknown kind** — falls back to `GenericRenderer`. Missing
   `samples.npz` (or non-`.npz` file) → idle panel; never crashes.
4. **Legacy `samples.pkl`** — broadcast still happens but the unified
   client ignores it; re-enable `image_display_client.py` in
   `mndv_config.yml` if you need to inspect a legacy dataset.

Forward-compatible: a new sample type only requires (a) MuRS writes
`sample_display_kind = '<new>'` per the schema and (b) MNDV adds a
`KIND_RENDERERS` entry plus a `BaseRenderer` subclass.

---

## 7 — Adding a new sample kind (template)

For a brand-new `sample_display_kind`:

1. Make sure the producer (e.g. MuRS) writes the new kind into `samples.npz`
   per the schema in `external/sample_display.py` — the namespaced
   `sample_display_*` keys, with `sample_display_kind = '<new_kind>'`.
2. In `mndv_constants.py`, add a row to `KIND_RENDERERS`:
   `'<new_kind>': '<NewKindRenderer>'`.
3. In `display_client.py`, implement `class NewKindRenderer(BaseRenderer)`:
   - `KIND = '<new_kind>'`
   - build the panel widgets in `__init__`
   - implement `_on_loaded` (data is already in `self.data`),
     `_on_cleared`, and `_on_point(point_id, head)`
   - use `self._label_at(name, point_id)` to read per-point labels
4. No host change needed. No new ZMQ message. No config change.
5. Document the new kind in `docs/data_format.md` (Samples NPZ table) and
   add a section here describing what the renderer shows.

For a brand-new top-level display **process** (rare — you'd only do this
if a renderer needs to live outside the unified Qt window): follow the
shape of `image_display_client.py`, then add the entry to
`mndv_config.yml :: displays.clients`. The spawn resolution tries
`{name}_display_client.py` then `{name}.py`.

---

## Cross-cutting rule

> **The host owns path resolution.** Once `_on_dataset_selected(child_path)`
> picks `<container>/bNNN/`, every broadcast must carry that *child* path
> (`data_dir`, frame `path`, etc.). Clients never compose container paths or
> stride across siblings.

This is the single invariant that keeps the batch-container layout transparent
to all current and future clients.

---

## Implementation checklist

### Routing v1 — key-set (v3.7.8, SUPERSEDED)

Replaced by routing v2 (kind-based) in v3.7.9. The `peek_samples_keys`
helper, `DISPLAY_TRIGGER_KEYS` registry, and `available_keys` field are
all gone — see §6.

### Routing v2 — kind-based (v3.7.9 — DONE)

- [x] `mndv_data.peek_samples_kind(ds_dir)` → reads `sample_display_kind`
      from `samples.npz` (None on missing/malformed; never crashes)
- [x] `mndv_data.write_samples_chunk(src, dst, start, end)` — copies or
      slices a `sample_display_*` schema NPZ
- [x] `convert_murs_to_mndv` co-locates `samples.npz` next to `nd.pkl`
      (full copy in single-output mode; sliced `[start:end]` per chunk
      in batch-split mode)
- [x] `mndv_constants.KIND_RENDERERS` (`kind` → renderer class name)
- [x] `mndv.py` LOAD_SAMPLES broadcast simplified to
      `samples_file` / `data_dir` / `labels` (no `kind`, no `available_keys`)
- [x] `mndv.py` spawn resolution tries `{name}_display_client.py` then
      `{name}.py` so the unified `display_client.py` can be listed as
      `display_client`
- [x] Unified `display_client.py` with `BaseRenderer`, `GenericRenderer`,
      and concrete renderers for every registered kind; loads `.npz`,
      dispatches via `KIND_RENDERERS`, falls back to `generic` on unknown
      kind
- [x] `mndv_config.yml :: displays.clients = [display_client]`
- [x] `docs/zmq_protocol.md` LOAD_SAMPLES row updated
- [x] `docs/data_format.md` — Samples NPZ Format section added
- [x] `docs/file_structure.md` — new file row + dataset tree updated
- [x] `CHANGELOG.md` — v3.7.9 entry

### Per-kind UIs (concrete vs stub)

- [x] `TimeSeriesRegressionRenderer` — climate-style 3 plots with vline
      band on clicked seq position; uses `sample_display_input_series`,
      `sample_display_target_true/pred`, `sample_display_input_names`,
      `sample_display_target_names`
- [x] `TextClassificationRenderer` — IMDB-style sentence chips with the
      clicked token outlined; optional per-token charge heatmap
      (divergent `RdBu_r` on signed `q`, sequential `Reds` on `|q|`).
      Charge is taken from `nd.pkl`'s clicked-head + clicked-layer slice
      (display dispatcher now co-loads `nd.pkl` next to `samples.npz`).
- [x] `TabularClassificationRenderer` — per-feature histogram grid; on
      click, red vline at the row's value across every subplot, clicked
      feature's subplot outlined in yellow, value table below the grid
      highlights the clicked feature row. Each cloud point maps to a
      `(sample, feature)` pair via `seq_pos = feature_idx`.
- [x] `SequencePredictionRenderer` — aliased in `KIND_RENDERERS` to
      `TimeSeriesRegressionRenderer`; the peaks schema is structurally
      identical to climate (`input_series` / `target_true` / `target_pred`
      with auto-generated channel names) so the same panel works.
- [ ] End-to-end smoke test on the climate / IMDB / diabetes / peaks
      datasets with the new client

---

## Files touched (v3.7.9)

| File | Change |
|------|--------|
| `display_client.py` | NEW — unified PyQt6 display, kind dispatch via `QStackedWidget` |
| `mndv_data.py` | added `peek_samples_kind`, `write_samples_chunk` |
| `generate_datasets.py` | `convert_murs_to_mndv` co-locates `samples.npz` |
| `mndv.py` | LOAD_SAMPLES no `kind`/`available_keys`; spawn falls back to `{name}.py` |
| `mndv_constants.py` | replaced `DISPLAY_TRIGGER_KEYS` with `KIND_RENDERERS` |
| `mndv_config.yml` | `displays.clients = [display_client]` |
| `image_display_client.py` | demoted to template (no longer in spawn list) |
| `docs/zmq_protocol.md`, `docs/data_format.md`, `docs/file_structure.md`, `CHANGELOG.md` | updated |
