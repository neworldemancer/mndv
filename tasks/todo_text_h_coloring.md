# Text Renderer — Head Coloring + Layer/Head Navigation

**Status**: Open (in progress)
**Priority**: medium — extends text inspection beyond per-head charge heatmap
**Touches**: `mndv_display/text.py :: TextClassificationRenderer` (+ shared helpers in `mndv_display/base.py`)

## Goal

Two related additions to the text-classification sample renderer:

1. **H-coloring mode** — for each token in the displayed sentence, pick the
   head with the most extreme rank of that token's charge among all heads
   (at the clicked layer), and color the token by that head's palette
   color (via `mndv_data.gen_color_16_colors`). Three sub-modes:
   - **`Head: top +q`** — head where charge has the highest *positive* rank
     (rank 0 = largest q). Token gets the color of that head.
   - **`Head: top -q`** — head where charge has the highest *negative* rank
     (rank 0 = smallest q).
   - **`Head: top |q|`** — head where `|q|` is the largest.
2. **Layer/head sliders** — once a point is clicked, two sliders below the
   color controls let the user scroll through (`layer_idx`, `head`)
   without re-clicking. Layer changes invalidate the rank cache;
   head only affects the Q-heatmap mode (head-coloring modes pick heads
   themselves, ignore the head slider).

## Why

The Q-heatmap mode answers "for **this head**, where is the charge mass?".
The H-coloring mode answers the dual: "for **each token**, which head cares
the most?". Useful for discovering head specialisation in attention-like
setups. The slider lets the user scrub through layers without losing the
clicked sample, which is the natural follow-up question.

## Data model

The rank for token `t` in head `h` at layer `L` is computed over the full
*layer slice* of head `h`'s charges (i.e. all `B × T` points at that
layer). Smallest rank index = "most extreme":

- mode `top +q`: `rank ← argsort(-q_layer_h)` → rank 0 is the largest q
- mode `top -q`: `rank ← argsort(q_layer_h)`  → rank 0 is the smallest q
- mode `top |q|`: `rank ← argsort(-|q_layer_h|)`

For each visible token, look up its rank in each head and pick
`h* = argmin_h rank_h[token]`. That head's palette color becomes the
token background.

`gen_color_16_colors()` returns shape `(1, 16, 3)`. Use
`palette = gen_color_16_colors()[0]` and index `palette[h % 16]`.

## Plan

### 1. Imports + state

In `display_client.py`:
- import `gen_color_16_colors` from `mndv_data` (already in same project)
- add module-level constants for the new combo entries

`TextClassificationRenderer.__init__` extra state:
```python
self._rank_cache = {}        # key=(layer, mode) → (H, M) int rank within layer
self._layer_indices_cache = {}  # key=layer → (M,) global indices
self._L = None               # total layer count (from labels.layer_idx)
self._H = None               # head count (from nd_data['heads'])
```

### 2. UI

Replace the single `ctrl` row with:

```
[Color: <combo>] [|q| check] [stretch]
[Layer: <slider 0..L-1>  <value label>]
[Head:  <slider 0..H-1>  <value label>]
```

`color_combo` items:
- `"None (highlight only)"`
- `"Charge heatmap"`
- `"Head: top +q"`
- `"Head: top -q"`
- `"Head: top |q|"`

The `|q|` checkbox stays only meaningful for `Charge heatmap`. Disable it
when the active mode is one of the Head modes.

### 3. Lifecycle hooks

- `_on_loaded`: compute `self._L`, `self._H`; configure both sliders'
  ranges; clear rank caches; sliders default to 0 until a point is
  clicked.
- `_on_cleared`: clear caches; reset slider ranges to `(0, 0)` and
  disable.
- `_on_point`: store `_last_point`, set sliders to clicked
  `(layer_idx, head)` (block signals while setting), trigger `_repaint`.
- Slider `valueChanged`:
  - Layer slider → update `_last_point[1] = new_layer`, repaint.
  - Head slider → update `_last_point[3] = new_head`, repaint.

### 4. Rank computation

```python
def _ensure_layer_ranks(self, layer_idx, mode):
    """Compute and cache (H, M) ranks for a given (layer, mode)."""
    key = (layer_idx, mode)
    if key in self._rank_cache:
        return self._rank_cache[key], self._layer_indices_cache[layer_idx]
    layer_arr = self._label_array('layer_idx')
    mask = layer_arr == layer_idx
    layer_idx_global = np.where(mask)[0]    # (M,)
    M = layer_idx_global.size
    ranks = np.full((self._H, M), -1, dtype=int)
    for h in range(self._H):
        q_h = self._charges_for_head(h)
        if q_h is None:
            continue
        q_layer = q_h[mask]
        if mode == 'top_pos':
            order = np.argsort(-q_layer, kind='stable')
        elif mode == 'top_neg':
            order = np.argsort(q_layer, kind='stable')
        elif mode == 'top_abs':
            order = np.argsort(-np.abs(q_layer), kind='stable')
        ranks[h, order] = np.arange(M)
    self._rank_cache[key] = ranks
    self._layer_indices_cache[layer_idx] = layer_idx_global
    return ranks, layer_idx_global
```

### 5. Per-token head pick

```python
def _heads_per_token(self, sample_idx, layer_idx, T_text, mode):
    ranks, layer_global = self._ensure_layer_ranks(layer_idx, mode)
    # Map token t → index within the layer slice
    sample_arr = self._label_array('sample_idx')
    seq_arr = self._label_array('seq_pos')
    out = np.full(T_text, -1, dtype=int)  # head index per token; -1 = none
    # Lookup table: global_idx → position in layer slice
    pos_in_layer = np.full(layer_arr.size, -1, dtype=int)
    pos_in_layer[layer_global] = np.arange(layer_global.size)
    for t in range(T_text):
        match = np.where(
            (sample_arr == sample_idx) & (seq_arr == t)
            & (np.arange(sample_arr.size) >= 0)  # pruning trick — see below
        )
        # Cheaper: precompute mask outside the loop. See implementation.
    return out
```
*Implementation note*: precompute the (sample, layer) mask once outside
the per-token loop to avoid O(T*S). Use a `(seq_pos → global_idx)` table
built from `where(mask)`.

### 6. Repaint integration

In `_repaint`, dispatch on `color_combo.currentText()`:
- `None` / `Charge heatmap` → existing branch unchanged.
- `Head: top +q/-q/|q|` → new branch:
  ```python
  heads_per_tok = self._heads_per_token(...)
  palette = gen_color_16_colors()[0]   # (16, 3)
  for t, tok in enumerate(tokens):
      h = heads_per_tok[t]
      if h >= 0:
          rgb = palette[h % len(palette)]
          bg = matplotlib.colors.to_hex(rgb)
          fg = self._readable_fg(rgb)
          ...
  ```

Status line shows the active mode + the picked-heads histogram, e.g.
`heads_picked: {0: 3, 1: 7, 2: 2}`.

### 7. Tooltip

Each token's `title=` attribute should include its rank in the picked
head (so hovering shows e.g. `seq_pos=7  head=2  rank=4/950`). Cheap
addition.

## Verification checklist

- [x] `py_compile display_client.py`
- [ ] Load IMDB-style dataset; click a point — sliders show
      clicked layer/head; sentence renders with clicked-token outline.
- [ ] Switch color mode to `Head: top +q` — tokens recolor; status shows
      `heads_picked: ...`.
- [ ] Drag layer slider → tokens re-pick heads (rank cache rebuilds for
      new layer). Confirm cached layer doesn't trigger recompute (debug
      print or timing).
- [ ] Drag head slider with `Head: top +q` mode active → tokens DO NOT
      change (head-coloring picks per token; head slider is for Q-heatmap
      mode). Switch to `Charge heatmap` → head slider takes effect.
- [ ] Switch to `Head: top -q` and `Head: top |q|` — verify color
      assignments differ from `top +q` for at least some tokens.
- [ ] `|q|` checkbox: disabled when in any head mode; re-enabled in
      Charge heatmap.
- [ ] Sanity: a token whose seq_pos isn't in the data (e.g. T_text >
      max seq_pos) renders without color, no exception.

## Files

| File | Change |
|------|--------|
| `display_client.py` | extend `TextClassificationRenderer`: combo + sliders + rank cache + head-pick logic |

No host changes (`mndv.py` is unaffected). No new ZMQ message. No data
format change.
