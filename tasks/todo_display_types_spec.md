# Display Types — Role & Load Contract

**Status**: Open — spec only (2026-04-26); informs `todo_batch_splitting.md` and any future display client
**Priority**: High — clarifies how each client consumes a (per-batch) MNDV dataset

## Purpose

MNDV spawns **two kinds of children** from the host (`mndv.py`):

1. **Render clients** — one per "head" (`head_renderer-NNNN`), defined in
   `mndv_cli.py`. Off-screen Open3D 3D viewport. Must run on a system with
   GL support (WSL/Linux).
2. **Display clients** — **one per data type** (image, text, …). Each is a
   sibling of `image_display_client.py`, copy-paste skeleton + data-specific
   rendering. Currently only `image_display_client.py` exists.
   Listed in `mndv_config.yml :: displays.clients` (the static list is the
   minimum bar; see "Auto-detection" below for the dynamic rule).

Both kinds receive their dataset context via ZMQ. Each kind has its **own load
contract** (which files it reads, when, from which directory). Future displays
must follow one of the patterns documented here so the batch-container layout
(see `todo_batch_splitting.md`) keeps "just working".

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
- **No code change needed in `mndv_cli.py`**, contingent on Step 2 of
  `todo_batch_splitting.md` sending the child path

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

## 6 — Auto-detection of which displays to spawn

Two ways the host can decide what to spawn for a given dataset:

**A. Static config (current)** — `mndv_config.yml :: displays.clients` lists
the names; every listed client is spawned regardless of whether the dataset has
anything for it.

**B. Inspect `samples.pkl` keys (proposed)** — at dataset load time, peek at
the top-level keys of `samples.pkl` and spawn only the matching clients:

| samples.pkl key(s) | Display |
|--------------------|---------|
| `'images'` (± `'images_zoomed'`) | image_display |
| `'sentences'` or `'tokens'` | text_display |
| `'series'` or `'sequences'` | sequence_display |
| `'features'` (± `'feature_names'`, `'class'`) | tabular_display |
| (none of the above) | no sample display, just heads |

Keep the static list as a **whitelist** (don't auto-spawn random clients), but
filter it down to clients whose trigger key is present.

This is forward-compatible: dropping a `histogram_display_client.py` only needs
its trigger key documented and added to the table above.

---

## 7 — Adding a new display type (template / contract)

To add e.g. `histogram_display_client.py`:

1. Decide what the client needs from the dataset (a file? a label? both?). The
   answer determines which broadcast it should subscribe to:
   - **Per-dataset payload** (loaded once on dataset switch) → consume
     `LOAD_SAMPLES` (or a new `LOAD_*` message added to the host); resolve via
     `Path(data_dir) / <file>`
   - **Per-point query** → consume `POINT_QUERY`
   - **Per-frame** → consume the frame index broadcast (currently render-only,
     would need a new host broadcast)
2. Add `<name>` to `mndv_config.yml :: displays.clients`
3. Implement the same DEALER-client skeleton as `image_display_client.py`
   (logger, ZMQ thread, message dispatch, Qt UI). Re-use the
   `SamplesLoadWorker` pattern for any background file load.
4. **Always resolve files relative to `data_dir`** sent by the host — never
   compute a hard-coded path. This is what lets the batch-container layout work
   without further client changes.
5. Document the new display in this file (a new top-level section) and in
   `docs/file_structure.md`.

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

- [ ] Confirm host code path (`mndv.py :: _on_dataset_selected`) passes the
      child `bNNN/` directory into both `LOAD_FRAMES_FILE` (via frame paths it
      hands to render clients) and `LOAD_SAMPLES`
- [ ] Add a small note in `docs/data_format.md` cross-referencing this spec
      under "Display clients"
- [ ] Add this file to `docs/file_structure.md` under Tasks

---

## Files likely touched

| File | Change |
|------|--------|
| `mndv.py` | (covered by `todo_batch_splitting.md` Step 2) make `_on_dataset_selected` aware of child dirs |
| `mndv_cli.py` | none expected — `parent.parent` already resolves correctly |
| `image_display_client.py` | none expected — relies on host-supplied `data_dir` |
| `mndv_config.yml` | none for this task; updated only when adding a new display |
| `docs/data_format.md` | one paragraph linking to this spec |
| `docs/file_structure.md` | add `tasks/todo_display_types_spec.md` row |
